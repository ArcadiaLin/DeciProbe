"""Complete policy selection on explicitly declared finite response hypotheses.

The execution backend is not an input to compare(). Hypotheses must be generated
from declared models or constructed examples, never from cached target responses.
"""

from dataclasses import asdict, dataclass, replace
from fractions import Fraction as F
from math import isfinite
from time import process_time_ns

from ..adapters import baselines
from ..adapters.synthetic import Endpoint, _read
from ..contracts.query import Controls
from ..operators.board import Board, comparable_menu
from ..runtime.ledger import NS
from ..runtime.session import Session, run
from ..runtime.trace_io import plan_binding
from .audit_price import estimate as audit_price
from .cell_quality import solve as cell_quality
from .conditional_floor import solve as conditional_floor
from .information import condition
from .robust import Outcome, Selection, select
from .universal import REFERENCE_PROGRAMS, reference_program


def _exact(x):
    return None if x is None else F(str(x))


@dataclass(frozen=True)
class World:
    """One full potential-response assignment, generated independently of execution."""

    name: str
    reference: tuple  # (id, latent reference bit)
    answers: tuple  # (action key, raw scalar, tuple for S2 or None for failure)
    model_id: str
    ratio: float = 1.0
    view: tuple = ()

    def validate(self, board, actions):
        if not self.name or not self.model_id:
            raise ValueError("identify the hypothetical source")
        y = dict(self.reference)
        if (
            len(y) != len(self.reference)
            or set(y) != set(board.ids)
            or not set(y.values()) <= {0, 1}
        ):
            raise ValueError("reference domain mismatch")
        records = dict(self.answers)
        if len(records) != len(self.answers) or not (
            board.by_key.keys() <= records.keys() <= {a.key for a in actions}
        ):
            raise ValueError("incomplete physical support, missing is not a failed response")
        if (
            type(self.ratio) not in (int, float)
            or not isfinite(self.ratio)
            or not 0 < self.ratio <= board.job.guarantees.max_charge_ratio
        ):
            raise ValueError("unsupported price shock")
        if self.ratio != 1 and board.job.guarantees.scope == "tariff-replay":
            raise ValueError("tariff-replay has no price shocks")
        records = {key: records[key] for key in board.by_key}
        for a in board.by_key.values():
            v = records[a.key]
            if v is None:
                if a.kind == "S0" and a.tier in board.job.guarantees.success:
                    raise ValueError("inconsistent S0 guarantee")
                continue
            if a.kind not in {"S0", "S1", "S2"}:
                raise ValueError("invalid request primitive")
            receipt = _read(a, v, 0.0)
            if receipt.invalid or receipt.overflow:
                raise ValueError("unsupported hypothetical response")
            records[a.key] = receipt.probabilities if a.kind == "S2" else receipt.probabilities[1]
            if (
                a.kind == "S0"
                and a.tier == board.ref
                and y[a.members[0]] != board.job.q.reference.decide(receipt.probabilities[1])
            ):
                raise ValueError("snapshot disagrees with its reference")
        return {i: int(value) for i, value in y.items()}, records


@dataclass(frozen=True)
class Strategy:
    """Native controls, a named frozen policy or a closed reference template."""

    name: str
    controls: Controls | None = None
    compilation: str | None = None

    def __post_init__(self):
        if (self.compilation is not None or self.name in REFERENCE_PROGRAMS) and (
            type(self.compilation) is not str
            or self.compilation not in REFERENCE_PROGRAMS
            or self.name != self.compilation
            or not isinstance(self.controls, Controls)
        ):
            raise ValueError("reserved reference program requires its own compilation")
        if self.controls is None and self.name not in baselines.names():
            raise ValueError("unregistered strategy")
        if self.controls is not None and self.name in baselines.names():
            raise ValueError("native strategy cannot shadow a frozen name")


@dataclass(frozen=True)
class Choice:
    result: Selection
    selected: Strategy | None
    worlds: tuple
    skipped: tuple
    cost_cpu_ns: int
    rows: tuple
    identity: tuple
    job: object
    quality_scope: str
    information: dict | None = None

    @property
    def execution_job(self):
        return _execution_job(program(self.job, self.quality_scope), self.selected)

    @property
    def interrupted(self):
        return bool(self.skipped or (self.information or {}).get("status") == "STATE_LIMIT")

    @property
    def status(self):
        if not self.selected and self.interrupted:
            return "PLANNING_INCOMPLETE"
        return self.result.status

    def to_dict(self):
        return {
            "status": self.status,
            "search_complete": not self.interrupted,
            "selection": self.result.to_dict(),
            "worlds": self.worlds,
            "omitted": self.skipped,
            "quality_scope": self.quality_scope,
            "request": asdict(self.job),
            "selected_compilation": self.selected.compilation if self.selected else None,
            "selected_program": asdict(self.execution_job) if self.selected else None,
            "simulation_cpu_ns": self.cost_cpu_ns,
            "rows": self.rows,
            "information": self.information,
        }


def program(job, quality_scope):
    """A root model constraint is assessed on *whole* policy outcomes.

    Generate the candidates with no per-path proxy for that constraint. Keep
    coverage, eligibility, weights, budget and audit unchanged. Never enable
    this relaxation without an explicit model-scope request.
    """
    if quality_scope not in {"hard", "model"}:
        raise ValueError("choose hard or model quality explicitly")
    if quality_scope == "hard" or not job.q.has_floor:
        return job
    inner = replace(job.q, utility_floor=None, epsilon_ref=None)
    return replace(job, contract=replace(job.contract, query=inner, goal="utility"))


def _execution_job(job, plan):
    """Derive the same internal contract for simulation, reporting and dispatch."""
    if plan is None or plan.controls is None:
        return job
    if plan.compilation is not None:
        compiled = reference_program(job, plan.compilation)
        if plan.controls != compiled.controls:
            raise ValueError("reference controls must match the compiled request")
        return compiled
    return replace(job, controls=plan.controls)


def _check_strategy(job, plan):
    cfg = plan.controls
    master = job.controls
    if cfg is None:
        r, q = job.contract, job.q
        if (
            r.coverage != "best"
            or r.eligibility != "direct"
            or r.audit_n
            or q.has_floor
            or job.guarantees.scope != "tariff-replay"
            or job.guarantees.max_charge_ratio != 1
            or q.budgets.tune
            or q.budgets.part
            or q.budgets.audit
        ):
            raise ValueError("frozen candidates require the common Main4 execution contract")
        info = baselines.describe(plan.name)
        if master.tiers and not set(info["tiers"]) <= set(master.tiers):
            raise ValueError("excluded model")
        if (info["upgrade"] and not master.upgrades) or not set(info["widths"]) <= set(
            master.widths
        ):
            raise ValueError("incompatible physical menu")
        if info["strategy"] in ("optimizer", "probe_then_freeze") and not {"S1", "S2"} <= set(
            master.groups
        ):
            raise ValueError("incompatible gate menu")
        if master.max_quotes is not None or master.cpu_ms is not None:
            raise ValueError("no matching planning limits on frozen V2")
    else:
        if (
            cfg.cpu_ms is not None
            or master.cpu_ms is not None
            or cfg.seed != master.seed
            or not set(cfg.groups) <= set(master.groups)
            or (cfg.upgrades and not master.upgrades)
            or (master.tiers and (not cfg.tiers or not set(cfg.tiers) <= set(master.tiers)))
            or not set(cfg.widths) <= set(master.widths)
            or (
                master.max_quotes is not None
                and (cfg.max_quotes is None or cfg.max_quotes > master.max_quotes)
            )
        ):
            raise ValueError("hypotheses need deterministic, compatible planning controls")


@dataclass(frozen=True)
class ViewOffer:
    """Published identity and full materialization price. No scores in this record."""

    identity: str
    cost: float


@dataclass(frozen=True)
class _ModelView:
    identity: str
    cost: float
    contents: tuple

    def purchase(self, ids):
        if len(self.contents) != len(ids) or set(dict(self.contents)) != set(ids):
            raise ValueError("missing hypothetical view")
        return self.contents


def _route(plan, job, bundle, cat, costs, backend, view):
    if plan.controls is not None:
        return run(job, bundle, cat, costs, backend, view=view)
    specs = {
        k: v for k, v in cat.bucket_specs.items() if v["feature"] in ("bm25", "keyword_overlap")
    }
    return baselines.run(
        plan.name,
        comparable_menu(job, bundle, cat, costs),
        cat,
        job.q,
        backend,
        costs,
        seed=job.controls.seed,
        bucket_specs=specs,
        enforce_ns=True,
        success=job.guarantees.success,
    )


def _outcome(plan, q, result, truth):
    # Realized paired difference in a model world. No hidden score is supplied
    # to a policy before its completion, including scores used to value regret.
    chosen = set(result.returned)
    tp = sum(truth[i] for i in chosen)
    fp = len(chosen) - tp
    m = sum(truth.values())
    if q.limit is not None:
        m = min(m, q.limit)
    u = _exact(q.r_tp) * tp - _exact(q.l_fp) * fp - _exact(q.l_fn) * (m - tp)
    if plan.controls is None:
        valid = baselines.valid_for_portfolio(result)
        audit = result.stats["round6_ns"]
        valid = valid and audit["ok"]
        cost = F(audit["spent_ns"], NS)
        calls = audit["calls"]
    else:
        valid = result.valid
        if result.cost is None:
            raise ValueError("unresolved model charge")
        cost = F(sum(result.spent_ns.values()), NS)
        calls = result.stats["calls"]
    if isfinite(q.budgets.exec) and plan.controls is None and cost > _exact(q.budgets.exec):
        valid = False
    return Outcome(u, u - _exact(q.r_tp) * m, cost, valid), {
        "plan": plan.name,
        "calls": calls,
        "returned": len(chosen),
        "valid": valid,
        "accounting_issue": audit["reason"] if plan.controls is None and not audit["ok"] else None,
        "status": result.stop_reason if plan.controls is None else result.status,
    }


def _identity(job, plan, scope, bundle, cat, costs, offer):
    return plan_binding(job, bundle, cat, costs, plan, scope), offer


def compare(
    job,
    bundle,
    cat,
    costs,
    plans,
    worlds,
    *,
    mode="common",
    probabilities=None,
    baseline=None,
    view_offer=None,
    max_paths=None,
    adapt=(),
    quality_scope="hard",
    max_states=100_000,
):
    """Simulate whole plans only on the declared support. No real endpoint parameter."""
    start = process_time_ns()
    inner = program(job, quality_scope)
    board = Board(inner, bundle, cat, costs)
    plans, worlds = tuple(plans), tuple(worlds)
    if not plans or not worlds or len({p.name for p in plans}) != len(plans):
        raise ValueError("need a nonempty menu of distinct strategies and a world set")
    if len({w.name for w in worlds}) != len(worlds):
        raise ValueError("ambiguous world")
    if max_paths is not None and (type(max_paths) is not int or max_paths < len(worlds)):
        raise ValueError("budget cannot even fund one full hypothesis panel")
    panel = [w.validate(board, bundle.actions) for w in worlds]
    book, rows, skipped = {}, [], []
    signals = {}
    if mode == "protect":
        plans = tuple(sorted(plans, key=lambda x: x.name != baseline))
    for plan in plans:
        _check_strategy(inner, plan)
        if plan.compilation is not None:
            if adapt and plan.name in adapt:
                raise ValueError("a reference completion cannot be a pilot continuation")
            # Full reference coverage implies an original minimum only if that
            # minimum fits the domain. Never erase an impossible count.
            if inner.contract.need(len(board.ids)) > len(board.ids) or any(
                (board.ref, i) not in board.point for i in board.ids
            ):
                raise ValueError("reference compilation needs a complete, eligible S0 domain")
        candidate = _execution_job(inner, plan)
        if max_paths is not None and len(rows) + len(worlds) > max_paths:
            skipped.append(plan.name)
            continue
        before_audit = candidate
        audit_board = None
        if candidate.contract.audit_n:
            # Simulate only up to freeze. The real audit draw is private until
            # the policy and result have both been fixed.
            audit_board = Board(candidate, bundle, cat, costs)
            if not candidate.contract.require_audit:
                quiet = replace(candidate.contract, audit_n=0, audit_seed=None, audit_delta=None)
                before_audit = replace(candidate, contract=quiet)
        outcomes = []
        signals[plan.name] = []
        for w, (truth, answers) in zip(worlds, panel, strict=True):
            view = None
            if plan.controls and plan.controls.access == "paid":
                if view_offer is None or len(w.view) != len(board.ids):
                    raise ValueError("missing materialization quote or world")
                view = _ModelView(view_offer.identity, view_offer.cost, w.view)
            endpoint = Endpoint(costs, lambda a, s=answers: s[a.key], ratio=w.ratio)
            if candidate.contract.require_audit:
                # The mandatory guard must affect this hypothetical policy as
                # well. Defer only its draw, keeping the pre-freeze pool limits.
                trial = Session(candidate, bundle, cat, costs, endpoint, view=view)
                completed = trial._finish(defer_audit=True)
            else:
                completed = _route(plan, before_audit, bundle, cat, costs, endpoint, view)
            valuation, report = _outcome(plan, job.q, completed, truth)
            if plan.compilation is not None:
                report["compilation"] = plan.compilation
            if audit_board is not None:
                estimate = audit_price(candidate, audit_board, completed)
                if (
                    candidate.contract.require_audit
                    and valuation.valid
                    and estimate["status"] not in {"FUNDED", "EXACT"}
                ):
                    raise ValueError("mandatory audit lost after model admission")
                valuation = replace(valuation, cost=valuation.cost + estimate["expected_ns"] / NS)
                report["audit"] = {**estimate, "expected_ns": str(estimate["expected_ns"])}
            outcomes.append(valuation)
            if plan.controls:
                signals[plan.name].append(completed.stats["pilot_signal"])
            rows.append(report | {"world": w.name})
        book[plan.name] = tuple(outcomes)
    params = {
        "mode": mode,
        "probabilities": probabilities,
        "baseline": baseline,
        "goal": job.contract.goal,
        "utility_floor": _exact(job.q.utility_floor),
        "epsilon_ref": _exact(job.q.epsilon_ref),
    }
    decision = select(book, **params)
    info = None
    if adapt:
        branches = {p.name: p.controls for p in plans if p.name in adapt}
        if len(branches) != len(adapt) or any(p.name == "conditional" for p in plans):
            raise ValueError("supply registered, distinct pilots and reserve 'conditional'")
        policy = values = None
        if missing := sorted(set(adapt) - book.keys()):
            info = {"status": "PANEL_LIMIT", "unpriced": tuple(missing)}
        elif mode == "expected" and probabilities is None:
            info = {"status": "NEED_PROBABILITIES"}
        elif mode == "expected" and job.q.has_floor:
            policy, values, info = conditional_floor(
                decision, branches, signals, max_states=max_states
            )
        elif job.q.has_floor and any(
            p.name in branches and not p.qualified for p in decision.plans
        ):
            extra, info = cell_quality(decision, branches, signals)
            for name, (cfg, outcome) in extra.items():
                if any(p.name == name for p in plans):
                    raise ValueError("reserved conditional strategy name")
                plans += (Strategy(name, cfg),)
                book[name] = outcome
            if extra:
                decision = select(book, **params)
        elif decision.status not in {"COMMON_OPTIMUM", "OPTIMAL", "NEED_PREFERENCE_OR_SIGNAL"}:
            info = {"status": decision.status}
        else:
            policy, values, info = condition(decision, branches, signals)
        if policy is not None:
            plans += (Strategy("conditional", policy),)
            book["conditional"] = values
            decision = select(book, **params)
    winner = next((p for p in plans if p.name == decision.name), None)
    return Choice(
        decision,
        winner,
        tuple((w.name, w.model_id) for w in worlds),
        tuple(skipped),
        process_time_ns() - start,
        tuple(rows),
        _identity(job, winner, quality_scope, bundle, cat, costs, view_offer),
        job,
        quality_scope,
        info,
    )


def dispatch(choice, bundle, cat, costs, backend, *, view=None):
    """Bind only the selected policy. Never select again using the realized endpoint."""
    if choice.selected is None or choice.selected.name != choice.result.name:
        raise ValueError("no authorized strategy")
    offer = ViewOffer(view.identity, view.cost) if view is not None else choice.identity[-1]
    if choice.selected.controls and choice.selected.controls.access == "paid" and view is None:
        raise ValueError("missing selected view")
    if (
        _identity(choice.job, choice.selected, choice.quality_scope, bundle, cat, costs, offer)
        != choice.identity
    ):
        raise ValueError("model, tariff, view, or public inputs changed")
    return _route(choice.selected, choice.execution_job, bundle, cat, costs, backend, view)
