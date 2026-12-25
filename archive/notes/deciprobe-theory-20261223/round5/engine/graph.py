"""T97. Public paid prefixes shared by independently executable programs."""

from collections import deque
from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from types import MappingProxyType

from physical import Feedback, Missing, Wave, count, ordered
from search import Illegal, Policy, combine, evaluate, gains, terminal

from .contract import Denied, Frame, typed_bill
from .coordinates import Coordinates
from .guards import Board, release_for
from .plans import proposals
from .running import Send, Stop, canonical, transition
from .stats import Catalog


class UnknownAction(Missing):
    """The declared law is only complete on a specified sublanguage."""

    def __init__(self, keys):
        self.keys = tuple(keys)
        super().__init__("NO_MODEL " + repr(self.keys))


@dataclass(frozen=True)
class Atom:
    truth: tuple[int, ...]
    mass: tuple


@dataclass(frozen=True)
class Model:
    """Hypothetical joint support, unrelated to the session's actual backend."""

    catalog: Catalog
    truths: tuple[tuple[int, ...], ...]
    predict: Callable  # (row index, public frame, hypothetical wave) -> Feedback
    protocol: str
    version: str
    complete: bool = False
    at_quote: bool = False
    declared_reference: tuple = ()  # optional static (key, bit or failure) per hypothetical row
    axes: Coordinates | None = None

    def __post_init__(self):
        if not all(type(x) is str and x.strip() for x in (self.protocol, self.version)):
            raise ValueError("name the protocol and device version")
        if self.declared_reference and len(self.declared_reference) != len(self.truths):
            raise ValueError("unaligned static reference declarations")
        if self.axes is not None and (
            type(self.axes) is not Coordinates
            or len(self.axes.vertices) != len(self.catalog.mass[0])
        ):
            raise ValueError("compiled model and mixture coordinates disagree")
        if type(self.at_quote) is not bool:
            raise ValueError("explicit exact settlement flag required")
        y = tuple(ordered(row) for row in ordered(self.truths))
        if len(y) != len(self.catalog.mass) or any(
            type(v) is not int or v not in (0, 1) for row in y for v in row
        ):
            raise ValueError("one binary hypothetical reference vector per support row")
        object.__setattr__(self, "truths", y)

    def bind(self, board):
        c = board.contract
        if self.catalog.source.scope != c.domain.identity or (self.protocol, self.version) != (
            c.protocol,
            board.version,
        ):
            raise Missing("B2 source scope, protocol or device mismatch")
        if self.complete is not True or board.hard is not True:
            raise Missing("B2 missing support or hard price guarantee")
        if self.catalog.source.kind == "ranking":
            raise Missing("B2 ranking predictions cannot certify a law")
        if any(len(row) != c.n for row in self.truths):
            raise ValueError("reference vectors must cover the declared domain")
        return tuple(Atom(y, v) for y, v in zip(self.truths, self.catalog.mass, strict=True))


def unrestricted(frame, wave):
    return True


@dataclass(frozen=True)
class Language:
    """The action class for both proposals and references."""

    name: str = "declared"
    ordered_batch: bool = True
    disabled: frozenset[str] = frozenset()
    permit: Callable = unrestricted
    disabled_keys: frozenset[str] = frozenset()

    def __post_init__(self):
        for field_name in ("disabled", "disabled_keys"):
            values = getattr(self, field_name)
            if type(values) not in (tuple, list, set, frozenset) or any(
                type(x) is not str or not x.strip() for x in values
            ):
                raise ValueError("supply a collection of nonempty request names")
            object.__setattr__(self, field_name, frozenset(values))
        if self.disabled.difference(("S0", "S1", "S2", "S4", "view")):
            raise ValueError("unknown disabled primitive")
        if (
            type(self.name) is not str
            or not self.name.strip()
            or type(self.ordered_batch) is not bool
        ):
            raise ValueError("declare scope and ordering convention")

    def accepts(self, f, a):
        if any(k not in f.spec for k in a.keys):
            raise Denied("NOT_EXPOSED")
        return (
            (self.ordered_batch or tuple(sorted(a.keys)) == a.keys)
            and not self.disabled_keys.intersection(a.keys)
            and not any(f.spec[k].kind in self.disabled for k in a.keys)
            and self.permit(f, a)
        )


@dataclass(eq=False)
class Node:
    frame: Frame
    evidence: object
    edges: dict = field(default_factory=dict)
    expanded: bool = False
    unknown: dict = field(default_factory=dict)
    listed: bool = False
    absent: tuple[str, ...] = ()

    @property
    def possible(self):
        return self.evidence.rows

    @property
    def log(self):
        return self.frame.log


def _proposal(f, op):
    step = op(f)
    if type(step) is Stop:
        return f.finish(f.admission() if step.answer is None else step.answer)
    if type(step) is Send:
        step = step.wave
    if type(step) is not Wave:
        raise Denied("BAD_PROPOSAL")
    return step


class Graph:
    """05. Seed complete programs, then optionally expand public histories.

    Compatible with the T73 evaluate and T77 Pareto kernels.
    """

    def __init__(self, board: Board, model: Model, language=None):
        if type(model) is not Model or not callable(model.predict):
            raise Missing("B2 supply a joint model with a public feedback law")
        self.board, self.model = board, model
        self.language = Language() if language is None else language
        self.worlds = model.bind(board)
        self.q = board.contract.query
        self.k, self.n = board.contract.k, board.contract.n
        self.h = len(self.worlds[0].mass)
        self.start = Node(board.frame(), model.catalog.condition())
        self.spec = set()
        self.nodes = []
        self._evidence = {}
        self._remember(self.start)
        self.programs, self.rejected = {}, {}
        self.checks, self.scanned = 0, 0
        self.refusals = {}
        self.unmodeled = set()
        self.unpriced = set()
        self._sealed = False

    def compile_goal(self, demand):
        """User priors always address the input generators, never a vertex sort order."""
        if self.model.axes is not None and demand.risk == "weighted":
            demand = replace(demand, prior=self.model.axes.weights(demand.prior))
        return demand.compile(self)

    def _remember(self, s):
        exempt = {key for key, kind in s.frame.missing_kinds if kind in self.language.disabled}
        s.absent = tuple(
            k
            for k, code in s.frame.declined
            if code == "UNOBSERVED" and k not in exempt and k not in self.language.disabled_keys
        )
        self.nodes.append(s)
        self.spec.update(s.frame.spec)
        pair = s.frame.coverage, s.frame.eligible
        if self._evidence.setdefault(s.log, pair) != pair:
            raise Missing("inconsistent registration for identical evidence")

    @property
    def complete(self):
        return all(s.expanded for s in self.nodes)

    @property
    def missing_replay(self):
        return tuple(sorted({k for s in self.nodes for k in s.absent}))

    @property
    def missing(self):
        return tuple(sorted(set(self.missing_replay) | self.unmodeled | self.unpriced))

    @property
    def scope(self):
        return self.language.name, "FULL" if self.complete else "PREFIXES", self.missing

    def evidence(self, log):
        return self._evidence[log]

    def stop(self, s):
        return s.frame.can_stop

    def waves(self, s):
        return s.edges.keys()

    def children(self, s, a):
        return s.edges.get(a, {})

    def reference_utility(self):
        return tuple(
            sum(w.mass[j] * self.q.tp * min(self.k, sum(w.truth)) for w in self.worlds)
            for j in range(self.h)
        )

    def _edge(self, s, a):
        if a in s.edges:
            return s.edges[a]
        f, b = s.frame, self.board
        if not self.language.accepts(f, a):
            raise Denied("OUTSIDE_LANGUAGE")
        bound = b.quote(f, a)

        def predict(i, wave):
            z = self.model.predict(i, f, wave)
            if (
                type(z) is not Feedback
                or not typed_bill(z.bill)
                or (self.model.at_quote and z.bill != bound)
                or any(x > cap for x, cap in zip(z.bill, bound, strict=True))
            ):
                raise Missing("B2 modeled payment outside quoted support")
            try:
                return canonical(b, f, wave, z)
            except Denied as e:
                raise Missing("B2 invalid modeled public receipt " + str(e)) from e

        result = {}
        for z, ev in s.evidence.branches(a, predict).items():
            try:
                child = transition(b, f, a, z, release_for(f, bound))
            except Denied as e:
                raise Missing("B2 model contradicts the hard profile") from e
            for i in ev.rows:
                if any(
                    self.worlds[i].truth[k] != p
                    for k, (t, p) in child.top.items()
                    if t == f.contract.ref
                ):
                    raise ValueError("hypothetical reference inconsistent with a valid read")
            result[z] = Node(child, ev)
        return result

    def _install(self, s, a, cells):
        if a not in s.edges:
            s.edges[a] = cells
            for t in cells.values():
                self._remember(t)

    def compile(self, op, *, start=None, extend=False):
        """Attempt a whole program. Commit no edges of an invalid baseline."""
        if extend and self._sealed:
            raise ValueError("compile before expanding")
        root = self.start if start is None else start
        stack, pending = [root], {}
        while stack:
            s = stack.pop()
            action = _proposal(s.frame, op)
            if type(action) is Wave:
                if not extend and action not in s.edges:
                    raise Denied("UNSEARCHED_ACTION")
                cells = self._edge(s, action)
                stack.extend(cells.values())
            else:
                cells = {}
            pending[s] = action, cells
        policy = {}
        for s in reversed(pending):
            a, cells = pending[s]
            policy[s] = Policy(a, {z: policy[t] for z, t in cells.items()})
        if extend:
            for s, (a, cells) in pending.items():
                if cells:
                    self._install(s, a, cells)
        return evaluate(self, policy[root], root)

    def seed(self, entries):
        for name, op in entries:
            if not name or name in self.rejected or name in self.programs:
                raise ValueError("name each baseline once")
            try:
                self.programs[name] = self.compile(op, extend=True)
            except UnknownAction as error:
                self.rejected[name] = str(error)
                self.unmodeled.update(error.keys)
            except (Denied, Illegal) as error:
                self.rejected[name] = str(error)
        return self

    def checkpoint(self):
        """Detach every mutable expansion table before saving a CPU fallback.

        Frozen frames, compiled points, hypotheses and feedback are immutable
        service inputs. Mutable graph nodes and their adjacency maps are not.
        """
        frozen = copy(self)
        images = {s: replace(s, edges={}, unknown=s.unknown.copy()) for s in self.nodes}
        for s, t in images.items():
            t.edges.update(
                {a: {z: images[x] for z, x in cells.items()} for a, cells in s.edges.items()}
            )
        frozen.nodes = list(images.values())
        frozen.start = images[self.start]
        for name in (
            "_evidence",
            "spec",
            "programs",
            "rejected",
            "refusals",
            "unmodeled",
            "unpriced",
        ):
            setattr(frozen, name, getattr(self, name).copy())
        frozen._sealed = True
        return frozen

    def grow(self, *, states=0, offers=None):
        """Breadth-first expansion after seeding. None means no cap on that axis."""
        if self._sealed:
            raise ValueError("graph already sealed")
        for limit in (states, offers):
            if limit is not None:
                count(limit)
        self._sealed = True
        queue = deque([self.start])
        while queue:
            if states is not None and self.scanned >= states:
                break
            s = queue.popleft()
            self.scanned += 1
            actions = proposals(s.frame, ordered_items=self.language.ordered_batch)
            for a in actions:
                if offers is not None and self.checks >= offers:
                    return self
                self.checks += 1
                try:
                    self._install(s, a, self._edge(s, a))
                except UnknownAction as e:
                    self.unmodeled.update(e.keys)
                    s.unknown[a] = self.board.quote(s.frame, a) if self.model.at_quote else None
                except Denied as e:
                    if e.code in ("NO_COST_GUARANTEE", "INCOMPLETE_QUOTE"):
                        self.unpriced.update(a.keys)
                        s.unknown[a] = None
                    self.refusals[e.code] = self.refusals.get(e.code, 0) + 1
            s.listed = True
            s.expanded = not s.unknown and not s.absent
            for cells in s.edges.values():
                queue.extend(cells.values())
        return self

    def _free(self, s, weights, *, wave=None, charge=None):
        """Reveal the entire reference, waive new fees and allow perfect coverage."""
        total = F(0)
        spent = self.q.budget.cost(s.log.spent)
        if charge is not None:
            spent += self.q.budget.cost(charge)
        activation = s.log.activation
        if wave is not None and not activation and set(self.q.monitor).intersection(wave.keys):
            activation = 2 if s.log.paid else 1
        for i in s.possible:
            gain, cost, coverage, now, later = weights[i]
            best = self.q.tp * min(self.k, sum(self.worlds[i].truth))
            use = (
                (0, now, later)[activation]
                if activation or not self.q.monitor
                else max(0, now if not s.log.paid and wave is None else 0, later)
            )
            total += gain * best - cost * spent + coverage * self.n + use
        return total

    def scalar(self, price, *, start=None, explain=False):
        """Exact optimum in the visited graph, outer bound in the declared language."""
        rule = price.checked(self.h)
        weights = rule.vectors(self.worlds)
        table = {}
        for s in reversed(self.nodes):
            best = lower = upper = None
            choices = {}
            if self.stop(s):
                answer = tuple(
                    i for _, i in gains(self, s.possible, weights, s.frame.eligible, self.k)
                )
                best = terminal(self, s, answer)
                lower = upper = rule.score(best)
                choices[answer] = (lower, upper)
            for a in self.waves(s):
                cells = self.children(s, a)
                sub = {z: table[t] for z, t in cells.items()}
                if any(x.upper is None for x in sub.values()):
                    choices[a] = (None, None)
                    continue
                hi = sum(x.upper for x in sub.values())
                upper = hi if upper is None else max(upper, hi)
                lo = None
                if all(x.point is not None for x in sub.values()):
                    lo = sum(x.lower for x in sub.values())
                    if lower is None or lo > lower:
                        lower = lo
                        best = combine(a, {z: x.point for z, x in sub.items()})
                choices[a] = (lo, hi)
            for a, charge in s.unknown.items():
                hi = self._free(s, weights, wave=a, charge=charge)
                choices[a] = (None, hi)
                upper = hi if upper is None else max(upper, hi)
            if not s.listed or s.absent:
                # An unobserved key can change an entire wave, including other fees.
                upper = self._free(s, weights)
            if best is not None:
                assert rule.score(best) == lower <= upper
            table[s] = Result(best, lower, upper, MappingProxyType(choices) if explain else None)
        return table[start or self.start]


@dataclass(frozen=True)
class Result:
    point: object
    lower: F | None
    upper: F | None
    branches: object
