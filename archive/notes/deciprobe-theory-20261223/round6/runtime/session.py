"""Dispatch only after complete-wave reservations. The planner has no backend handle."""

from dataclasses import asdict, dataclass
from math import fsum
from time import process_time_ns

from system.v2.gates import existence, witness_gate

from ..applicability.cover import Completion, funded
from ..applicability.issuance import guard
from ..contracts.quality import beyond_ceiling
from ..operators.board import Board, Packet
from ..operators.verify import coalesce, followup
from ..optimizer.routes import Planner
from ..statistics.feedback import Feedback
from .finish import Frozen, audit, freeze, reference_need
from .ledger import NS, Ledger, debit


class _Opening(Exception):
    """A public reservation, intercepted before execution or materialization."""


class Halt(Exception):
    """Operational failure. Preserve the trace and all outstanding liabilities."""


@dataclass(frozen=True)
class Run:
    status: str
    frozen: Frozen
    audit: dict
    spent_ns: dict
    stats: dict
    waves: tuple
    routes: tuple
    events: tuple

    @property
    def returned(self):
        return self.frozen.returned

    @property
    def cost(self):
        if self.stats["unsettled"]:
            return None
        return sum(self.spent_ns.values()) / NS

    @property
    def valid(self):
        return self.frozen.met and self.status in {
            "STOP",
            "FLOOR_MET",
            "PLANNING_TIME",
            "PLANNING_QUOTES",
            "REFERENCE_FILLED",
        }

    def to_dict(self, *, detail=False):
        result = {
            "status": self.status,
            "valid": self.valid,
            "spent_ns": self.spent_ns,
            "quality": self.frozen.quality,
            "covered": self.frozen.covered,
            "returned": self.returned,
            "audit": self.audit,
            "stats": self.stats,
        }
        if detail:
            result.update(
                waves=self.waves, routes=self.routes, events=self.events, frozen=asdict(self.frozen)
            )
        return result


def check_observation(a, obs):
    if obs.key != a.key or obs.card_seconds is None:
        raise ValueError("invalid settlement identity")
    if obs.invalid or obs.overflow:
        return
    p = obs.probabilities
    n = 2 if a.kind != "S2" else len(a.members) + 2
    if len(p) != n or any(not 0 <= x <= 1 for x in p) or abs(fsum(p) - 1.0) > 1e-6:
        raise ValueError("malformed receipt")


class Session:
    def __init__(self, job, bundle, cat, costs, backend, *, view=None):
        self.started = process_time_ns()
        self.board = b = Board(job, bundle, cat, costs)
        self.job = job
        self.book = Ledger(job)
        self.issuance = guard(b, self.book)
        self.e = Feedback(b)
        required = reference_need(job.q, len(b.ids))
        self.backup = Completion(b, self.book, reference_count=required or 0)
        self.issue = self.backup.issue
        if self.issue != "INFEASIBLE_COUNT" and self.issuance["status"] not in {
            "OPTIONAL",
            "GUARDED",
        }:
            self.issue = self.issuance["status"]
        elif self.issue == "INFEASIBLE_COVERAGE_IN_MENU" and self.issuance["reserve_ns"]:
            self.issue = "NO_JOINT_WITNESS"
        if required is None:
            self.issue = (
                "INFEASIBLE_UTILITY_CEILING"
                if beyond_ceiling(job.q, len(b.ids))
                else "POSITIVE_FLOOR_NEEDS_LAW"
            )
        if self.issue:
            self.backup.release()
        self.initial_witness = tuple(
            tuple(a.key for a in packet) for packet, _ in self.backup.jobs.values()
        )
        self.released_at = None
        self.planner = Planner(b, self.book, self.e, self.backup)
        self.backend = backend
        self.view = view
        self.waves = []
        self.pending = {}
        self.failures = {}
        self.finished = False
        self.frozen = None
        self.source = dict(backend.provenance()) if hasattr(backend, "provenance") else {}
        other = getattr(backend, "surface", None)
        if (
            other is not None
            and costs.mode == "surface"
            and other is not costs.surface
            and (
                getattr(other, "version", None) != costs.version
                or getattr(other, "tables", None) != getattr(costs.surface, "tables", None)
            )
        ):
            raise ValueError("backend surface mismatch")
        if self.source.get("surface_version", costs.version) != costs.version:
            raise ValueError("backend tariff mismatch")
        self.spent_purpose = {}

    def ask(self, packet, *, draw=False, follow=0):
        b, book = self.board, self.book
        acts = packet.actions
        if not acts or len(acts) > self.job.controls.widths[-1]:
            raise ValueError("invalid packet width")
        keys = tuple(a.key for a in acts)
        if (
            len(set(keys)) != len(acts)
            or self.planner.seen.intersection(keys)
            or any(b.by_key.get(a.key) != a for a in acts)
        ):
            raise ValueError("illegal dispatch")
        if (self.frozen is not None) != (packet.purpose == "audit"):
            raise ValueError("freeze boundary")
        prices = b.prices(acts)
        amount = book.reserve(prices)
        suffix = None if draw or packet.account == "audit" else self.backup.reserve_after(packet)
        if suffix is not None and not funded(book, packet.account, amount + follow, suffix):
            raise ValueError("would break a promised completion")
        book.start(packet.account, amount, follow, draw=draw)
        self.planner.seen.update(keys)
        event = {
            "phase": packet.purpose,
            "account": packet.account,
            "keys": keys,
            "price": prices,
            "reserve_ns": amount,
            "follow_ns": follow,
            "draw": draw,
        }
        if suffix is not None:
            event["remaining_witness_ns"] = suffix
        self.waves.append(event)
        if self.backend is None:
            raise _Opening(event)
        try:
            rows = tuple(self.backend.execute(acts))
            if len(rows) != len(acts) or tuple(o.key for o in rows) != keys:
                raise ValueError("incomplete or permuted settlement")
            actual = sum(debit(o.card_seconds) for o in rows)
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise Halt("SETTLEMENT_UNKNOWN") from exc
        okay = book.settle(actual)
        self.spent_purpose[packet.purpose] = self.spent_purpose.get(packet.purpose, 0) + actual
        event.update(charged_ns=actual, receipts=tuple(asdict(o) for o in rows))
        if not okay or any(
            debit(o.card_seconds) > debit(p * book.ratio) for p, o in zip(prices, rows, strict=True)
        ):
            raise Halt("PRICE_BREACH")
        if self.job.guarantees.scope == "tariff-replay" and any(
            debit(o.card_seconds) != debit(p) for p, o in zip(prices, rows, strict=True)
        ):
            raise Halt("TARIFF_MISMATCH")
        try:
            for a, o in zip(acts, rows, strict=True):
                check_observation(a, o)
                if o.invalid or o.overflow:
                    self.failures[a.key] = o.error or ("overflow" if o.overflow else "invalid")
                    if a.kind == "S0" and a.tier in self.job.guarantees.success:
                        raise Halt("SUCCESS_BREACH")
                    if (o.error or "").startswith("SUPPORT_FAILURE"):
                        raise Halt("SUPPORT_FAILURE")
        except (ValueError, TypeError) as exc:
            raise Halt("INVALID_RECEIPT") from exc
        return tuple(zip(acts, rows, strict=True))

    def _direct(self, packet, *, draw=False):
        changed, pairs = set(), set()
        rows = self.ask(packet, draw=draw)
        for a, row in rows:
            i = a.members[0]
            raw = None if row.invalid or row.overflow else row.probabilities[1]
            if draw and raw is not None:
                self.pending.pop(a.key)
            pairs.update(self.e.direct(a, raw, len(self.waves), packet.purpose))
            changed.add(i)
        changed.update(self.e.update(pairs))
        self.planner.refresh(changed)
        if not draw:
            self.backup.complete(self.backup.credit(packet))
        return rows

    def _group(self, packet):
        b, e, book = self.board, self.e, self.book
        acts = packet.actions
        if len({(a.kind, a.tier, a.k, len(a.members)) for a in acts}) != 1:
            raise ValueError("mixed gate family")
        if (b.job.q.has_floor or b.job.contract.need(len(b.ids))) and acts[
            0
        ].tier not in b.job.guarantees.success:
            raise ValueError("no verification guarantee for hard contract")
        members = [i for a in acts for i in a.members]
        if len(set(members)) != len(members) or any(
            e.store.items[i].status != "unjudged" for i in members
        ):
            raise ValueError("groups must be fresh and disjoint")
        recourse = tuple(followup(b, book, a) for a in acts)
        if not all(
            self.backup.compatible(a, r.direct) for a, r in zip(acts, recourse, strict=True)
        ):
            raise ValueError("would consume outstanding completion key")
        if any(x.key in self.planner.seen for r in recourse for x in r.direct):
            raise ValueError("unavailable verification")
        results = self.ask(packet, follow=sum(r.reserve for r in recourse))
        gates = b.cat.gates
        obligations, labels, closed = [], [], set()
        for (a, row), rec in zip(results, recourse, strict=True):
            fresh = tuple(range(len(a.members)))
            p = None if row.invalid or row.overflow else row.probabilities
            if a.kind == "S1":
                branch = existence(None if p is None else p[1], fresh, gates["theta_open"])
            else:
                branch = witness_gate(p, fresh, gates["theta0"], gates["theta1"])
            labels.append(branch.branch)
            required = tuple(rec.direct[j] for j in branch.verify)
            self.pending.update({x.key: a.key for x in required})
            obligations.append(required)
            for j, i in enumerate(a.members):
                if j not in branch.verify:
                    if row.invalid or row.overflow:
                        raise ValueError("invalid gate cannot close")
                    e.store.close(i, a.key, None)
                    closed.add(i)
        self.waves[-1].update(
            branch=labels[0] if len(labels) == 1 else tuple(labels), verify=tuple(self.pending)
        )
        if self.job.contract.coverage in ("logical", "best"):
            e.covered.update(closed)
        self.planner.refresh(closed)
        verified = []
        for chunk in coalesce(b, book, obligations):
            verified.extend(self._direct(Packet(chunk, "verify"), draw=True))
        book.clear()
        if self.pending:
            raise Halt("UNFULFILLED_VERIFICATION")
        self.backup.complete(self.backup.credit(packet))
        if self.planner.history is not None and acts[0].tier == b.ref:
            self.planner.history.observe(e.store.items[members[0]].bucket, results, verified)

    def _materialize(self):
        if self.job.controls.access != "paid":
            return
        # Only a full-domain BGE service can unlock this access path. No derived
        # groups are made public by this interface.
        if self.view is None:
            self.planner.stats["view_not_offered"] += 1
            return
        if not any(x.get("feature") == "bge_m3_cos" for x in self.board.cat.bucket_specs.values()):
            self.planner.stats["view_without_partition"] += 1
            return
        if not self.view.identity or self.view.cost <= 0:
            raise ValueError("paid materialization needs an identity and positive fee")
        amount = debit(self.view.cost)
        if not funded(self.book, "part", amount, self.backup.total):
            self.planner.stats["view_unfunded"] += 1
            return
        self.book.start("part", amount)
        if self.backend is None:
            raise _Opening(
                {
                    "phase": "materialize",
                    "account": "part",
                    "id": self.view.identity,
                    "reserve_ns": amount,
                    "remaining_witness_ns": self.backup.total,
                }
            )
        self.book.settle(amount)
        self.spent_purpose["materialize"] = amount
        self.waves.append(
            {
                "phase": "materialize",
                "account": "part",
                "charged_ns": amount,
                "id": self.view.identity,
                "remaining_witness_ns": self.backup.total,
            }
        )
        try:
            values = dict(self.view.purchase(self.board.ids))
            if values.keys() != set(self.board.ids) or any(
                not -1 <= v <= 1 for v in values.values()
            ):
                raise ValueError("invalid materialization")
        except Exception as exc:
            raise Halt("MATERIALIZATION_FAILED") from exc
        self.e.view = values

    def _buy(self):
        cfg, e = self.job.controls, self.e
        if not e.pilot_finished or e.anchors >= cfg.anchors:
            return False
        candidates = e.anchor_candidates(self.planner.seen)
        for size in range(len(candidates), 0, -1):
            packet = Packet(candidates[:size], "anchor", "tune")
            fee = self.book.reserve(self.board.prices(packet.actions))
            if funded(self.book, "tune", fee, self.backup.reserve_after(packet)):
                self._direct(packet)
                e.anchors += size
                return True
        return False

    def _execute(self):
        if self.issue:
            return self.issue
        q, r, cfg, e = self.job.q, self.job.contract, self.job.controls, self.e
        n = len(self.board.ids)
        if (r.goal == "cost" or q.K == 0) and freeze(self.board, e).met:
            return "FLOOR_MET" if q.has_floor else "STOP"
        self._materialize()
        released = False
        while True:
            covered = len(e.covered) >= r.need(n)
            if covered:
                if (r.goal == "cost" or q.K == 0) and (
                    not q.has_floor or freeze(self.board, e).met
                ):
                    return "FLOOR_MET" if q.has_floor else "STOP"
                if q.K != float("inf") and sum(e.known.values()) >= q.K:
                    # At a saturated lower-tier score, the frozen ID tie rule
                    # can retain an unverified item. Do not claim it was verified.
                    returned = freeze(self.board, e).returned
                    if len(returned) == q.K and all(e.known.get(i) == 1 for i in returned):
                        return "REFERENCE_FILLED"
                    return "STOP"
                if not q.has_floor and self.backup.jobs:
                    self.released_at = len(self.waves)
                    self.backup.release()
            if not self.planner.exhausted and self._buy():
                continue
            if not released and (e.anchors >= cfg.anchors or self.planner.exhausted):
                self.book.release_tune()
                released = True
            packet = self.planner.propose()
            if packet is None:
                if not released and self.book.release:
                    self.book.release_tune()
                    released = True
                    continue
                return self.planner.exhausted or "STOP"
            if packet.purpose == "bind":
                continue
            if packet.purpose == "group":
                self._group(packet)
            else:
                self._direct(packet)

    def run(self):
        return self._finish(defer_audit=False)

    def _finish(self, *, defer_audit):
        if self.finished or self.backend is None:
            raise PermissionError("single execution only")
        self.finished = True
        if self.backend.claim() is False:
            raise PermissionError("backend did not grant a fresh query")
        try:
            status = self._execute()
        except Halt as err:
            status = str(err)
        self.frozen = frozen = freeze(self.board, self.e)
        normal = status in (
            "STOP",
            "REFERENCE_FILLED",
            "FLOOR_MET",
            "PLANNING_QUOTES",
            "PLANNING_TIME",
        )
        report = {"status": "NOT_RUN"}
        boundary = len(self.waves)
        if normal and not frozen.met:
            status = "UNMET_CONTRACT"
        if normal and frozen.met and defer_audit:
            # Internal hypothesis simulation only. No real sampling draw.
            report = {"status": "DEFERRED"}
        elif normal and frozen.met:
            try:
                report = audit(self, frozen)
                if self.job.contract.require_audit and report["status"] not in {"BOUND", "EXACT"}:
                    raise Halt("ISSUANCE_BREACH")
            except Halt as err:
                status = str(err)
                report = {"status": "ABORTED"}
        stats = {
            "scope": self.board.provenance,
            "issuance": self.issuance,
            "backup": {
                "initial": self.initial_witness,
                "released_at": self.released_at,
                "final_ns": self.backup.total,
            },
            "source": self.source,
            "catalog": self.board.cat.version,
            "pricing": self.board.costs.version,
            "query": asdict(self.job),
            "n": len(self.board.ids),
            "access": self.e.access_log,
            "pilot_signal": tuple(self.e.signal),
            "map": self.e.fits,
            "anchors": self.e.anchors,
            "calls": len(self.planner.seen),
            "quotes": self.planner.quotes,
            "excluded": dict(self.planner.stats),
            "omitted": dict(self.board.omitted),
            "failures": self.failures,
            "pending": self.pending,
            "held_ns": self.book.hold,
            "frozen_after_wave": boundary,
            "unsettled": self.book.active,
            "planning_ns": self.planner.cpu,
            "purpose_ns": self.spent_purpose,
            "total_cpu_ns": process_time_ns() - self.started,
        }
        if self.planner.history is not None:
            stats["history"] = self.planner.history.snapshot()
        return Run(
            status,
            frozen,
            report,
            dict(self.book.used),
            stats,
            tuple(self.waves),
            tuple(self.planner.trace),
            tuple(self.book.events),
        )


def run(job, bundle, cat, costs, backend, *, view=None):
    return Session(job, bundle, cat, costs, backend, view=view).run()


def preview(job, bundle, cat, costs, *, view_offer=None):
    """First fully guarded decision, without any backend or paid feature content."""
    session = Session(job, bundle, cat, costs, None, view=view_offer)
    opening = None
    try:
        status = session._execute()
    except _Opening as first:
        status = "READY"
        opening = first.args[0]
    assert not session.book.used["exec"] and not session.book.used["part"]
    return {
        "status": status,
        "opening": opening,
        "spent_ns": dict(session.book.used),
        "initial_backup_ns": session.backup.total,
        "issuance": session.issuance,
        "lower_ns": session.backup.lower,
        "actions": len(session.board.by_key),
        "omitted": dict(session.board.omitted),
        "excluded": dict(session.planner.stats),
        "quotes": session.planner.quotes,
        "routes": tuple(session.planner.trace),
    }
