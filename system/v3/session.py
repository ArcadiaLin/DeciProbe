"""Single-owner execution, atomic plan replacement and deterministic trace checking."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from system.layer2.backends.replay import ReplayBackend

from .model import History, Task, settle
from .planner import Law, Review, review
from .programs import Program, fixed, quote


@dataclass(frozen=True)
class Snapshot:
    task: Task
    laws: tuple[Law, ...]
    baseline: Program
    current: Program
    history: History = field(default_factory=History)
    decisions: tuple[tuple[int | None, Review], ...] = ()

    @property
    def version(self) -> int:
        return len(self.history.receipts) + len(self.decisions)

    @property
    def returned(self) -> tuple[str, ...]:
        return self.history.returned(self.task)


def _initial(task: Task, laws: tuple[Law, ...], baseline: Program) -> Snapshot:
    baseline.validate(task, History())
    if task.full:
        if baseline != fixed(task):
            raise ValueError("coverage comparison starts from reference direct scan")
        if quote(task, History(), baseline).reserve_ns > task.cap:
            raise ValueError("no affordable reference completion in the registered menu")
    return Snapshot(task, laws, baseline, baseline)


def _review(s: Snapshot, allowance: int | None) -> Review:
    return review(s.task, s.history, s.current, s.laws, s.version, allowance)


def _accept(s: Snapshot, allowance: int | None, report: Review) -> Snapshot:
    return replace(s, current=report.selected, decisions=s.decisions + ((allowance, report),))


def verify(s: Snapshot) -> None:
    """Reconstruct decisions, orders, charges and freeze from the disclosed transcript alone."""
    replay = _initial(s.task, s.laws, s.baseline)
    for _ in range(s.version):
        h = replay.history
        i = len(replay.decisions)
        if i < len(s.decisions) and s.decisions[i][1].version == replay.version:
            allowance, report = s.decisions[i]
            if report != _review(replay, allowance):
                raise ValueError("decision mismatch")
            replay = _accept(replay, allowance, report)
            continue
        if len(h.receipts) >= len(s.history.receipts):
            raise ValueError("invalid decision version")
        obs = s.history.receipts[len(h.receipts)].observation
        order = quote(s.task, h, replay.current)
        if order.stop or order.key != obs.key:
            raise ValueError("unapproved dispatch")
        replay = replace(replay, history=settle(s.task, h, obs, order.reserve_ns))
    if s.history.stop:
        stop = quote(s.task, replay.history, replay.current).stop
        replay = replace(replay, history=replace(replay.history, stop=stop))
    if s != replay:
        raise ValueError("checkpoint mismatch")


class Paused:
    """Single-use handoff. A public snapshot on its own cannot resume execution."""

    def __init__(self, state: Snapshot, backend: ReplayBackend):
        self._state = state
        self._backend = backend

    def resume(self) -> Session:
        if self._backend is None:
            raise ValueError("handoff already used")
        s = self._state
        verify(s)
        session = Session(s.task, self._backend, s.baseline, s.laws)
        session._state = s
        self._backend = None
        return session


class Session:
    """Only advance() can buy a response. No backend handle is passed to the planner."""

    def __init__(
        self, task: Task, backend: ReplayBackend, baseline: Program, laws: tuple[Law, ...] = ()
    ):
        self._state = _initial(task, laws, baseline)
        self._backend = backend
        self._offer: tuple[int | None, Review] | None = None

    def snapshot(self) -> Snapshot:
        return self._state

    def pause(self) -> Paused:
        """Transfer the replay handle in-process, discarding any uncommitted proposal."""
        if self._backend is None:
            raise ValueError("session is paused")
        paused = Paused(self._state, self._backend)
        self._backend = self._offer = None
        return paused

    def plan(self, allowance: int | None = None) -> Review:
        if self._backend is None:
            raise ValueError("session is paused")
        self._offer = None
        report = _review(self._state, allowance)
        self._offer = (allowance, report)
        return report

    def commit(self, report: Review) -> None:
        if (
            self._offer is None
            or self._offer[1] is not report
            or report.version != self._state.version
        ):
            raise ValueError("stale or foreign review")
        self._state = _accept(self._state, self._offer[0], report)
        self._offer = None

    def advance(self) -> Snapshot:
        s = self._state
        if self._backend is None:
            raise ValueError("session is paused")
        if s.history.stop:
            raise ValueError("already frozen")
        self._offer = None
        order = quote(s.task, s.history, s.current)
        if order.stop:
            history = replace(s.history, stop=order.stop)
        else:
            (obs,) = self._backend.execute((s.task.action(order.key),))
            if obs.key != order.key:
                raise ValueError("replay key mismatch")
            history = settle(s.task, s.history, obs, order.reserve_ns)
        self._state = replace(s, history=history)
        return self._state

    def finish(self) -> Snapshot:
        """Stop optional search and execute every remaining obligation."""
        while not self._state.history.stop:
            self.advance()
        return self._state
