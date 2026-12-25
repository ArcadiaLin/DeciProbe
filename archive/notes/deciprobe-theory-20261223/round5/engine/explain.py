"""Explain a query using its public graph. No backend, regeneration or additional purchase."""

from fractions import Fraction as F

from physical import Bill, Feedback, Missing, Wave
from runtime import _reserves

from . import (
    assembly,
    blindfold,
    candidates,
    certified,
    cohorts,
    count_game,
    coverage_game,
    direct_risk,
    issuance,
    linked,
    menu_regret,
    reference,
    wide_quota,
)
from .contract import Denied, typed_bill
from .graph import Graph, unrestricted
from .solve import Decision, _score, _solve


def _path(g, history):
    node = g.start
    trail = {}
    for action, paid in history:
        trail[node] = action
        try:
            node = node.edges[action][paid]
        except KeyError as exc:
            raise Denied("UNKNOWN_PREFIX") from exc
    return node, trail


class _Restricted:
    """Only restrict choices at specified nodes. Their other feedback branches stay intact."""

    scalar = Graph.scalar

    def __init__(self, g, trail):
        self.graph = g
        self.programs = {}
        self.trail = trail

    def __getattr__(self, name):
        return getattr(self.graph, name)

    def stop(self, s):
        return self.graph.stop(s) and self.trail.get(s) is None

    def waves(self, s):
        if s not in self.trail:
            return self.graph.waves(s)
        a = self.trail[s]
        return (a,) if a is not None else ()


def compare_moves(d: Decision, history=()):
    """Exact small-domain counterfactuals. Require each lottery ticket to follow the path.

    Scores are root values under initial promises, not conditional posterior scores.
    The alternative may redesign all off-path branches before the first dispatch.
    None as move means stop with an optimally chosen legal answer.
    """
    return tuple(_score_trial(d, a, trial) for a, trial in _move_trials(d, history))


def _move_trials(d, history):
    g = d.graph
    if not g.complete or d.goal is None:
        raise Missing("complete graph and a fixed criterion required")
    s, trail = _path(g, history)
    for a in (*g.waves(s), None):
        if a is not None or g.stop(s):
            yield a, _Restricted(g, {**trail, s: a})


def _score_trial(d, a, trial):
    choice = _solve(trial, d.goal)
    status = choice.status
    score = choice.fixed if choice.plan else None
    if d.per_law:
        if choice.plan:
            status = "PRESERVES_COMMON_OPTIMUM"
            score = tuple(_score(choice.plan, goal) for goal in d.per_law)
        elif status == "PROMISE_CONFLICT":
            status = "BREAKS_COMMON_OPTIMUM"
    return a, status, score


def _move(a):
    if isinstance(a, Wave):
        return {"keys": a.keys, "gates": tuple((g.cut, g.witness) for g in a.gates)}
    return {"stop": True} if a is None else {"stop": True, "answer": a}


def _profile(x):
    return {"utility": x.value, "cost": x.cost, "logical": x.covered, "activation": x.uses}


def _first_moves(plan):
    return tuple({"weight": w, "first": _move(x.policy.move)} for w, x in plan.parts)


def _conflict(d, details):
    """Expose the witnesses already used by the proof. These are not an instruction to dispatch."""
    if len(d.conflict) == 4 and type(d.conflict[0]) is int:
        k, delta, weights, improves = d.conflict
        return {
            "kind": "interior_improvement",
            "priority": k,
            "strict_gain": delta,
            "mixture": weights,
            "endpoint_plan": _first_moves(d.safe),
            "improving_plan": _first_moves(improves),
        }
    examples = []
    for i, proof in enumerate(d.proof[: d.graph.h]):
        plan = proof.plan
        entry = {"law": i, "tickets": _first_moves(plan)}
        if details:
            entry.update(
                scores=tuple(_score(plan, goal) for goal in d.per_law),
                margins=tuple(tuple(plan.value(r) for r in goal.promises) for goal in d.per_law),
            )
        examples.append(entry)
    return {
        "kind": "no_joint_optimum",
        "informed_optima": d.conflict,
        "informed_examples": tuple(examples),
        "joint_test": d.proof[d.graph.h].status,
    }


def advice_summary(report, *, steps, cpu_ms=None, purpose="optimal"):
    """Public information requirements only. No automatic transition from B1 to execution."""
    from .advice import diagnose

    try:
        a = diagnose(report, steps=steps, cpu_ms=cpu_ms, purpose=purpose)
    except Missing as error:
        return {"status": "UNAVAILABLE", "reason": str(error)}
    return {
        "status": a.stop,
        "purpose": purpose,
        "scope": "perfect external label before dispatch, unchanged hard support",
        "lower": a.lower,
        "upper": a.upper,
        "bits": ((a.lower - 1).bit_length(), (a.upper - 1).bit_length()),
        "attempts": a.attempts,
        "solves": a.solves,
        "cpu_ns": a.cpu_ns,
        "groups": tuple(
            {"laws": t.profiles, "tickets": _first_moves(t.decision.plan)} for t in a.groups
        ),
    }


def _point(d):
    plan = d.plan
    if plan is None:
        return {}
    result = {}
    for field, name in (
        ("value", "utility"),
        ("cost", "cost"),
        ("covered", "logical"),
        ("uses", "activation"),
    ):
        result[name] = tuple(
            sum(w * getattr(x, field)[i] for w, x in plan.parts)
            for i in range(len(getattr(plan.parts[0][1], field)))
        )
    result.update(
        initial_margins=tuple(plan.value(r) for r in d.goal.promises),
        scores=tuple(_score(plan, goal) for goal in d.per_law)
        if d.per_law
        else _score(plan, d.goal),
        tickets=_first_moves(plan),
    )
    return result


def _entitlements(f):
    budget = f.contract.query.budget
    balances = tuple(
        cap - budget.charge(f.log.spent.add(Bill(audit=budget.hold)), axes)
        for axes, cap in budget.rows()
    )
    return {
        "ready_keys": f.ready,
        "declined": f.declined,
        "owed": tuple(sorted(f.log.owed)),
        "eligible": tuple(sorted(f.eligible)),
        "provisional": f.admission(),
        "can_stop": f.can_stop,
        "deficits": tuple((c.kind, c.scope, n) for c, n in f.missing),
        "coverage": tuple(tuple(sorted(v)) for v in f.coverage),
        "spent": f.log.spent,
        "balances": balances,
        "probe_spent": f.state.probe_spent,
        "released": f.log.released,
    }


def _branches(s, p, offset=0):
    branches = []
    for z, nxt in p.children.items():
        t = s.edges[p.move][z]
        numbers = tuple(
            m / b if b else None for m, b in zip(t.evidence.mass, s.evidence.mass, strict=True)
        )
        continuation = _move(nxt.move)
        if "answer" in continuation:
            continuation["answer"] = tuple(offset + i for i in continuation["answer"])
        branches.append(
            {
                "probability": numbers,
                "hypothetical_reads": z.reads,
                "hard_rows": len(t.possible),
                "paid": z.bill,
                "owed": tuple((tier, offset + i) for tier, i in sorted(t.log.owed)),
                "eligible": tuple(offset + i for i in sorted(t.frame.eligible)),
                "next": continuation,
            }
        )
    return branches


def prefix(d: Decision, history=(), *, resolve=False):
    """Summarize one prefix. Child masses include hard rows of zero nominal mass."""
    g = d.graph
    history = tuple(history)
    s, _ = _path(g, history)
    f = s.frame
    result = _entitlements(f)
    result.update(
        ready_after_exclusions=tuple(
            k
            for k in result["ready_keys"]
            if k not in g.language.disabled_keys and f.spec[k].kind not in g.language.disabled
        ),
        modeled_waves=tuple(_move(a) for a in g.waves(s)),
        support_rows=len(s.possible),
        likelihood=s.evidence.mass,
        active_laws=s.evidence.active,
        listed=s.listed,
        unknown=tuple(_move(a) for a in s.unknown),
    )
    if d.plan:
        tickets = []
        for weight, x in d.plan.parts:
            p = x.policy
            for a, z in history:
                if p.move != a or z not in p.children:
                    break
                p = p.children[z]
            else:
                caps = _reserves(p, g.q.budget)[p]
                branches = _branches(s, p)
                tickets.append(
                    {
                        "root_weight": weight,
                        "action": _move(p.move),
                        "reserve": caps,
                        "branches": tuple(branches),
                    }
                )
        result["matching_original_tickets"] = tuple(tickets)
    if resolve:
        result["if_required_from_start"] = tuple(
            {"action": _move(a), "status": status, "root_scores": score}
            for a, status, score in compare_moves(d, history)
        )
    return result


def _linked_move(p, stage=None):
    while type(p.move) is int or p.move is None:
        if type(p.move) is int:
            stage = p.move
        p = p.children[None]
    if type(p.move) is Wave:
        return {**_move(p.move), "stage": stage}
    return {"stop": True, "selection": p.move}


def _direct_search(x, details):
    choice = x.result
    data = {"tp_regret_interval": (x.lower, x.upper)}
    if x.base_interval is not None:
        data["initial_interval"] = x.base_interval
    if (y := x.count_search) is not None:
        data["count_search"] = {
            "mode": y.mode,
            "classes": len(y.groups),
            "grid": y.grid,
            "states": y.states,
            "transitions": y.edges,
            "layouts": y.layouts,
            "calls": y.calls,
            "bounds": (y.lower, y.upper),
        }
        if details:
            data["count_search"].update(price_classes=y.groups, dual=y.dual)
    if isinstance(choice, coverage_game.Decision):
        data.update(
            mode=choice.mode,
            candidates=choice.candidates,
            reachable=len(choice.reachable),
            tickets=len(choice.parts),
        )
        if details:
            data.update(
                dual=choice.dual,
                lottery=tuple(
                    (p, tuple((b.ids, b.fee) for b in w.batches)) for p, w in choice.parts
                ),
            )
    elif isinstance(choice, count_game.Decision):
        data.update(mode=choice.mode, fee_cap=choice.fee, tickets=len(choice.parts))
        if details:
            data.update(lottery=tuple((w, p.fee) for w, p in choice.parts))
    elif isinstance(choice, wide_quota.Decision):
        data.update(
            mode="width-circle" if choice.randomize else "width-fixed",
            fee_cap=choice.fee,
            reachable=len(choice.reachable),
            attempt_bounds=(choice.m, choice.n),
            singles_dominate=False,
        )
        if details:
            data.update(sizes=choice.sizes, reachable_ids=choice.reachable)
    else:
        if x.tariff is not None:
            data["singles_dominate"] = True
        data.update(
            mode=choice.plan.mode,
            fee_cap=choice.plan.fee,
            lower_certificate=choice.witness.kind,
            static_upper=choice.static.regret,
            pure=choice.deterministic.regret,
        )
    return data


def describe(report, *, details=False, resolve=False):
    """Machine-readable public certificate summary. Exact rationals are preserved."""
    result = {
        "domain": report.domain,
        "protocol": report.protocol,
        "status": report.status,
        "basis": report.basis,
        "method": report.method,
        "metric": report.metric,
        "lower": report.lower,
        "upper": report.upper,
        "ready": report.ready,
        "scope": report.scope,
        "reason": report.reason,
        "baseline": report.baseline,
        "selected_named": report.selected_named,
        "cpu_ns": report.cpu_ns,
        "interrupted": report.interrupted,
        "static_execution": report.can_stream,
        "work": vars(report.work).copy() if report.work is not None else None,
        "protect": report.protected,
        "languages": tuple(
            {
                "domain": domain,
                "name": lang.name,
                "ordered_batch": lang.ordered_batch,
                "disabled": tuple(sorted(lang.disabled)),
                "disabled_keys": tuple(sorted(lang.disabled_keys)),
                "custom_permit": lang.permit is not unrestricted,
            }
            for domain, lang in report.classes
        ),
    }
    x = report.result
    if report.board is not None:
        c = report.board.contract
        q = c.query
        result["contract"] = {
            "reference_tier": c.ref,
            "version": report.board.version,
            "mapping": c.mapping_id,
            "threshold": c.threshold,
            "tie_positive": c.tie_positive,
            "limit": q.k,
            "min_score": q.min_score,
            "min_tier": q.min_tier,
            "objective_accounts": q.budget.minimize,
            "weights": (q.tp, q.fp, q.fn),
            "accounts": Bill._fields,
            "units": q.budget.units,
            "limits": q.budget.rows(),
            "hold": q.budget.hold,
            "earmark": q.budget.earmark,
            "coverage": tuple((a.kind, a.need, a.scope) for a in c.needs),
            "probe_cap": report.board.probe_cap,
        }
    if isinstance(x, Decision):
        g = x.graph
        src = g.model.catalog.source
        result["model"] = vars(src).copy()
        if report.demand:
            result["contract"].update(vars(report.demand))
        if g.model.axes is not None:
            axes = g.model.axes
            result["model"]["coordinate_order"] = "input rows" if axes.by_row else "input columns"
            result["model"]["vertex_weights"] = axes.vertices
        if x.per_law:
            result["score_scope"] = "one original objective vector per compiled law"
        result["search"] = {
            "nodes": len(g.nodes),
            "expanded": g.scanned,
            "offers": g.checks,
            "named": len(g.programs),
            "rejected": len(g.rejected),
            "refusals": g.refusals.copy(),
            "unsupported": tuple(sorted(g.unmodeled)),
            "missing_prices": tuple(sorted(g.unpriced)),
            "missing_replay": g.missing_replay,
            "complete": g.complete,
        }
        result["predicted"] = _point(x)
        result["solves"] = tuple(
            {
                "scope": "full graph" if g.complete else "generated subgraph only",
                "purpose": (
                    "objective"
                    if not x.per_law
                    else f"law {i}"
                    if i < g.h
                    else "common optimum feasibility"
                    if i == g.h
                    else "common promises feasibility"
                ),
                "status": r.status,
                "fixed": r.fixed,
                "calls": r.calls,
            }
            for i, r in enumerate(x.proof)
        )
        if x.basis == "B1":
            result["conflict"] = _conflict(x, details)
        if x.status == "JOINT_CONFLICT":
            result["conflict"] = {
                "kind": "no_joint_feasibility",
                "joint_test": x.proof[-1].status,
                "informed_optima": tuple(z.fixed for z in x.proof[: g.h]),
            }
        if details:
            result["named"] = {k: _profile(v) for k, v in g.programs.items()}
            result["rejected"] = g.rejected.copy()
            result["initial"] = prefix(x, resolve=resolve and g.complete and x.goal is not None)
    elif isinstance(x, linked.Answer):
        task = x.task
        c = task.contract
        q = c.query
        result["contract"] = {
            "limit": q.k,
            "order": task.order,
            "risk": task.target.risk,
            "priorities": task.target.priorities,
            "prior": task.target.prior,
            "epsilon": task.target.epsilon,
            "floor": task.target.floor,
            "randomize": task.target.randomize,
            "capacity": task.capacity,
            "units": q.budget.units,
            "coverage": tuple((k.kind, k.need, k.scope) for k in c.needs),
            "reference_tier": c.ref,
            "threshold": c.threshold,
            "tie_positive": c.tie_positive,
            "min_tier": q.min_tier,
            "min_score": q.min_score,
            "weights": (q.tp, q.fp, q.fn),
        }
        result["model"] = {
            "independence": task.independence,
            "labels": task.labels,
            "sources": tuple(vars(g.model.catalog.source).copy() for g in x.context.graphs),
        }
        result["search"] = {
            **dict(
                zip(
                    (
                        "states",
                        "edges",
                        "profiles",
                        "max_front",
                        "max_queue",
                        "calls",
                        "points",
                        "templates",
                    ),
                    x.stats,
                    strict=True,
                )
            ),
            "complete": x.complete,
            "bins": task.bins,
            "utility_error": x.error,
            "missing_replay": tuple(g.missing_replay for g in x.context.graphs),
            "local_nodes": tuple(len(g.nodes) for g in x.context.graphs),
        }
        result["predicted"] = {
            "scores": x.scores,
            "reference_utility": x.context.reference_utility(),
            "tickets": tuple(
                {
                    "weight": w,
                    "first": _linked_move(v.policy),
                    "reserve": v.policy.hold,
                    "utility_lower": v.value,
                    "cost": v.cost,
                    "coverage": v.covered,
                }
                for w, v in x.plan.parts
            )
            if x.plan
            else (),
        }
    elif isinstance(x, assembly.Answer):
        c = x.task.contract
        result["contract"] = {
            "quota": None,
            "reference_tier": c.ref,
            "threshold": c.threshold,
            "tie_positive": c.tie_positive,
            "epsilon": x.task.epsilon,
            "randomize": x.task.randomize,
            "capacity": x.task.capacity,
            "units": c.query.budget.units,
            "coverage": tuple((k.kind, k.need, k.scope) for k in c.needs),
        }
        result["model"] = {
            "independence": x.task.independence,
            "sources": tuple(vars(t.graph.model.catalog.source).copy() for t in x.tables),
        }
        result["search"] = {
            "states": x.choice.states,
            "transitions": x.choice.transitions,
            "pricing_calls": x.calls,
            "named_status": x.named.status,
            "named_lower": x.named.lower,
            "attempts": tuple(t.attempts for t in x.tables),
            "missing_replay": tuple(t.graph.missing_replay for t in x.tables),
            "nodes": tuple(len(t.graph.nodes) for t in x.tables),
        }
        if details:
            from .stage_run import inspect_plan

            result["search"]["policies"] = tuple(
                inspect_plan(x, p, details=True)[1] for w, p in x.choice.parts
            )
            result["search"]["menus"] = tuple(
                {
                    "options": {k: v.profile.rows for k, v in t.choices.items()},
                    "rejected": t.graph.rejected.copy(),
                }
                for t in x.tables
            )
        result["predicted"] = {
            "loss": x.choice.loss,
            "cost": x.choice.upper,
            "tickets": tuple(
                {
                    "weight": w,
                    "first": _move(x.tables[0].choices[p.pick(0, x.task.capacity)].policy.move),
                    "reserve": p.reserve(0, x.task.capacity),
                    "loss": p.loss,
                    "cost": p.cost,
                }
                for w, p in x.choice.parts
            ),
        }
    elif isinstance(x, issuance.Plan):
        result["predicted"] = {
            "utility": x.utility,
            "issued": x.issued,
            "valid": x.valid,
            "per_law_cost": x.prices,
            "criterion_cost": x.cost,
        }
        result["search"] = {"states": x.states, "frontier": x.frontier, "scope_status": x.status}
        result["tickets"] = tuple(
            {
                "weight": w,
                "first": _move(p(report.board.frame()).wave)
                if hasattr(p(report.board.frame()), "wave")
                else _move(None),
            }
            for w, p in x.parts
        )
    elif isinstance(x, direct_risk.Answer):
        result["search"] = _direct_search(x, details)
    elif isinstance(x, menu_regret.Answer):
        result["contract"].update(vars(x.target))
        result["search"] = {
            "tp_regret_interval": (x.lower, x.upper),
            "against": "informed feasible, same menu and caps, reference confirmations only",
            "screen": vars(x.screen).copy(),
            "zero_scope": (
                "EMPTY_QUOTA"
                if x.screen.method == "EMPTY_QUOTA"
                else "NO_REFERENCE_FITS"
                if x.screen.maximum_count == 0
                else "ALL_ATTEMPTS_AFFORDABLE"
                if x.screen.universal_count == x.board.contract.n
                else "FEASIBLE_COMPARATOR_ONLY"
            )
            if x.upper == 0
            else None,
        }
        if x.refinement is not None:
            y = x.refinement
            stats = {
                "selected": x.use_counts,
                "mode": y.mode,
                "classes": len(y.groups),
                "grid": y.grid,
                "states": y.states,
                "transitions": y.edges,
                "layouts": y.layouts,
                "calls": y.calls,
                "initial_interval": x.initial_interval,
                "nonleaking_game": (y.lower, y.upper),
                "tickets": len(y.parts),
            }
            if details:
                stats.update(price_classes=y.groups, dual=y.dual)
                stats["lottery"] = tuple((p, route.fee, route.fixed) for p, route in y.parts)
            result["search"]["mixed_game"] = stats
            if x.use_counts:
                result["search"].update(schedule_type=y.mode, fee_cap=y.fee)
        if x.direct is not None:
            result["search"]["direct_subproblem"] = _direct_search(x.direct, details)
        if x.slots is not None:
            result["search"].update(
                schedule_type="universal_slots",
                slots=x.slots.size,
                fee_cap=x.slots.fee,
                padding=tuple(k for b in x.slots.batches for k in b.extra),
            )
            if details:
                result["search"]["schedule"] = tuple(vars(b).copy() for b in x.slots.batches)
        if x.window is not None:
            result["search"]["fee_cap"] = x.window.fee
            if details:
                result["search"]["schedule"] = tuple((b.ids, b.fee) for b in x.window.batches)
    elif isinstance(x, blindfold.Decision):
        result["search"] = {
            "capacity": x.capacity,
            "minimum_tp_regret": x.minimum,
            "comparator": x.comparator,
        }
        if x.plan:
            result["predicted"] = {
                "attempts": x.plan.attempts,
                "worst_fee": x.plan.fee,
                "schedule": x.plan.runs,
                "worst_tp_regret": x.plan.regret,
            }
    elif isinstance(x, certified.Answer):
        source = x.target.calibration
        result["contract"].update(
            epsilon=x.target.epsilon,
            randomize=x.target.randomize,
            objective="minimize additive bounds on mean execution fees",
            stationary=x.target.stationary,
            feedback=x.target.feedback,
        )
        result["model"] = {
            "source": vars(source.source).copy() if source else None,
            "family_delta": source.delta if source else None,
            "per_mean_alpha": source.alpha if source else None,
            "precision_bits": source.bits if source else None,
            "registered": len(source.cohorts)
            if isinstance(source, cohorts.Pooled)
            else len(source.histograms)
            if source
            else 0,
        }
        if isinstance(source, cohorts.Pooled):
            result["model"].update(
                comparison_count=sum(c.tests for c in source.cohorts),
                cohorts=tuple(
                    {
                        "name": c.name,
                        "basis": c.basis,
                        "kind": c.kind,
                        "width": c.width,
                        "gate": (c.gate.cut, c.gate.witness),
                        "targets": len(c.targets),
                        "sample_size": sum(x.frequency for x in c.cells),
                    }
                    for c in source.cohorts
                ),
            )
        result["search"] = {
            "capacity": x.capacity,
            "generated": x.choice.generated,
            "direct": x.direct,
            "segments": len(x.segments),
            "omitted": x.omitted,
            "missing_replay": x.unavailable,
            "checkpoint": x.snapshot,
        }

        def trigger(s):
            q = s.switch
            if q is None:
                return None
            return {
                "lead": q.lead.edge.tag,
                "follow": q.follow.edge.tag,
                "if_fallback_at_most": q.rule.cutoff,
                "then": _move(q.follow.first.wave),
                "else": tuple(_move(a.wave) for a in q.follow.full),
                "activation_lower": q.rule.lower_probability,
                "maximizing_activation": q.rule.maximizing_probability,
            }

        result["predicted"] = {
            "mean_cost_upper": x.choice.upper,
            "mean_loss_upper": x.loss,
            "tickets": tuple(
                {
                    "weight": w,
                    "first": _move(x.segments[path[0].tag].first.wave),
                    "steps": tuple(e.tag for e in path),
                    "triggers": tuple(
                        trigger(x.segments[e.tag])
                        for e in path
                        if x.segments[e.tag].switch is not None
                    ),
                    "reserve": sum(e.hold for e in path),
                    "cost_bound": sum(e.cost for e in path),
                    "loss_sum": sum(e.loss for e in path),
                }
                for w, path in x.choice.parts
            ),
        }
        if details:
            result["menu"] = tuple(
                {
                    "tag": tag,
                    "positions": (s.edge.start, s.edge.end),
                    "first": _move(s.first.wave),
                    "price": s.first.price,
                    "full": tuple((_move(a.wave), a.price) for a in s.full),
                    "witness": tuple((i, _move(a.wave), a.price) for i, a in s.singles),
                    "reserve": s.edge.hold,
                    "cost_bound": s.edge.cost,
                    "loss_bound": s.edge.loss,
                    "calibration": vars(s.bound).copy() if s.bound else None,
                    "trigger": trigger(s),
                }
                for tag, s in x.segments.items()
            )
    elif isinstance(x, reference.Answer):
        result["search"] = {
            "capacity": x.capacity,
            "full_first": x.must_start_full,
            "checks": x.cost.checks,
            "schedule": x.cost.schedule,
        }
    elif x is not None and hasattr(x, "expanded"):
        result["search"] = {"expanded": x.expanded}
        if hasattr(x, "fixed_interval"):
            result["search"].update(
                fixed_interval=x.fixed_interval, chosen_upper=x.chosen_upper, exact=x.complete
            )
    return result


def quality(frozen, q):
    """Sharp intervals over all reference completions of paid decisions, before audit."""
    if frozen is None:
        return None
    strata = frozen.strata()
    lo = tuple(r[0] for r in strata)
    hi = tuple(sum(r) for r in strata)

    def utility(fp, outside):
        hits = len(frozen.returned) - fp
        k = frozen.size if q.k is None else q.k
        return hits * q.tp - fp * q.fp - min(k - hits, outside) * q.fn

    return {
        "known_reference_count": len(frozen.known),
        "unknown_reference_count": frozen.size - len(frozen.known),
        "blocked_for_audit": len(frozen.blocked),
        "reference_regret_interval": (frozen.loss(*lo), frozen.loss(*hi)),
        "utility_interval": (utility(*hi), utility(*lo)),
    }


def ledger(report, run):
    """Actual charges and freeze, independent of optional planning diagnostics."""
    if report.method in ("serial", "linked"):
        return {
            "status": run.status,
            "reason": run.reason,
            "spent": run.spent,
            "overspent": run.overspent,
            "frozen": run.final.returned if run.final else None,
            "quality": quality(run.final, report.result.task.contract.query),
            "unresolved": run.unresolved,
            "draw": run.draw,
            "stages": run.stages,
        }
    if isinstance(run, blindfold.Run):
        job = report.result.plan.job
        return {
            "status": run.status,
            "reason": run.reason,
            "spent": run.spent,
            "known_spent": run.known_spent,
            "overspent": None if run.spent is None else run.spent > job.budget,
            "attempted": run.attempted,
            "unresolved_count": job.size - run.valid,
            "frozen": run.returned,
            "valid": run.valid,
            "invalid": run.invalid,
            "start": run.start,
        }
    if report.method in ("exchange", "beta", "beta-uniform"):
        return {
            "status": run.status,
            "spent": run.spent,
            "frozen": run.returned,
            "waves": len(run.records),
        }
    review = isinstance(run, issuance.Result)
    out = run.outcome if review else run
    data = {
        "status": out.status,
        "reason": out.reason,
        "terminal_revision": out.revision,
        "spent": out.spent,
        "overspent": out.overspent,
        "provisional": out.frame.admission(),
        "unresolved": out.unresolved,
        "owed": tuple(sorted(out.frame.log.owed)),
        "probe_spent": out.probe_spent,
        "frozen": out.final.returned if out.final else None,
        "quality": quality(out.final, out.frame.contract.query),
    }
    if review:
        data["audit"] = {
            "status": run.status,
            "reason": run.reason,
            "spent_total": run.spent,
            "purchases": len(run.records),
            "overspent": run.overspent,
        }
        if run.report is not None:
            data["audit"].update(
                lower=run.report.lower,
                upper=run.report.upper,
                hard_upper=run.report.hard_upper,
            )
    return data


def _serial_context(answer, run):
    """Reconstruct the pre-dispatch choices from the selected lottery ticket alone."""
    from .stage_run import _draw

    plan, _ = _draw(answer.choice, answer.task, lambda _: run.draw[1])
    for record in run.records:
        t = record.ticket
        j = t.stage
        if t.local_turn == 0:
            table = answer.tables[j]
            s = table.graph.start
            _, offset, name, cash, _ = run.stages[j]
            p = table.choices[name].policy
        branches = _branches(s, p, offset)
        for row in branches:
            balance = cash - s.log.spent.exec - row["paid"].exec
            row["exec_after"] = balance
            if row["next"].get("stop"):
                row["stage_return"] = row["next"].get("answer", ())
                if j + 1 < len(answer.tables):
                    program = plan.pick(j + 1, balance)
                    row["next_program"] = program
                    row["next_stage"] = j + 1
                    row["next"] = _move(answer.tables[j + 1].choices[program].policy.move)
                else:
                    row["next"] = _move(None)
        yield {
            "balance_before": cash - s.log.spent.exec,
            "program": name,
            "branches": tuple(branches),
            "local_can_stop": s.frame.can_stop,
            "local_choices": tuple(_move(a) for a in s.edges),
            "local_complete": s.expanded,
        }
        if record.settled_reads is not None:
            z = Feedback(record.settled_reads, t.due)
            s, p = s.edges[p.move][z], p.children[z]


def _linked_context(answer, run):
    likelihood = (F(1),) * answer.context.h
    prior = answer.task.target.prior
    # Index only the queue as it stood *before* each section. In particular,
    # never use the actual winning identities to label a hypothetical sibling.
    queues = {}
    saved = ()
    for j, _, snapshot in run.queue_log:
        queues[j] = saved
        saved = tuple((v, i) for i, v in snapshot)
    for r, (node, p) in zip(run.records, run.observations, strict=True):
        j = r.ticket.stage
        branches = _branches(node, p, r.ticket.offset)
        for branch, (z, nxt) in zip(branches, p.children.items(), strict=True):
            move = _linked_move(nxt, j)
            ranks = move.get("selection")
            if type(ranks) is tuple:
                added = candidates.entries(
                    answer.context.graphs[j],
                    node.edges[p.move][z],
                    r.ticket.offset,
                    answer.task.bins,
                )
                pool = candidates.retain(queues.get(j, saved) + added, answer.context.k)
                move["answer"] = tuple(pool[i][1] for i in ranks)
            branch["next"] = move
        incoming = likelihood
        if r.settled_reads is not None:
            z = Feedback(r.settled_reads, r.ticket.due)
            post = node.edges[p.move][z].evidence.mass
            likelihood = tuple(
                l * m / a if a else F()
                for l, m, a in zip(incoming, post, node.evidence.mass, strict=True)
            )
        info = {
            "likelihood": incoming,
            "held": tuple((i, v) for v, i in queues.get(j, saved)),
            "local_can_stop": node.frame.can_stop,
            "branches": tuple(branches),
            "local_choices": tuple(_move(a) for a in node.edges),
            "local_complete": node.expanded,
        }
        if prior:
            weights = tuple(v * l for v, l in zip(prior, incoming, strict=True))
            info["posterior"] = tuple(w / sum(weights) for w in weights) if sum(weights) else None
        yield info


def trace(report, run, *, resolve=False):
    """Enrich the ledger without making it depend on an explanation being available."""
    data = ledger(report, run)
    if isinstance(run, blindfold.Run) or report.method in ("exchange", "beta", "beta-uniform"):
        return data
    if report.method in ("serial", "linked"):
        steps = []
        context = _linked_context if report.method == "linked" else _serial_context
        if report.method == "linked":
            data["held_after_stage"] = run.queue_log
        for r, ctx in zip(run.records, context(report.result, run), strict=True):
            t = r.ticket
            bill = getattr(getattr(r.receipt, "feedback", None), "bill", None)
            steps.append(
                {
                    "turn": t.turn,
                    "stage": t.stage,
                    "before": ctx,
                    "local_scope": t.local_scope,
                    "offset": t.offset,
                    "action": _move(t.wave),
                    "reason": r.reason,
                    "members": tuple(tuple(t.offset + j for j in q.ids) for q in t.requests),
                    "first": r.first,
                    "reserve": r.reserve,
                    "actual": bill if typed_bill(bill) else None,
                    "incorporated": r.settled_reads is not None,
                    "settled_reads": r.settled_reads,
                    "owed_after": r.owed,
                    "provisional_after": r.returned,
                    "provisional_scope": "stage" if report.method == "linked" else "query",
                }
            )
        data["steps"] = tuple(steps)
        return data
    out = run.outcome if isinstance(run, issuance.Result) else run
    d = report.result
    can_explain = isinstance(d, Decision) and d.graph.board.contract == out.frame.contract
    history = out.frame.state.history
    resolve = resolve and can_explain and d.goal is not None
    steps = []
    for i, r in enumerate(out.records):
        z = getattr(r.receipt, "feedback", None)
        bill = getattr(z, "bill", None)
        step = {
            "turn": r.ticket.turn,
            "action": _move(r.ticket.wave),
            "reason": r.reason,
            "first": r.first,
            "reserve": r.reserve,
            "actual": bill if typed_bill(bill) else None,
            "owed_after": r.owed,
            "provisional_after": r.returned,
            "released": r.released,
            "incorporated": i < len(history),
            "settled_reads": r.settled_reads,
        }
        if r.remaining_checks is not None:
            step["remaining_checks"] = r.remaining_checks
            step["members"] = tuple(q.ids for q in r.ticket.requests)
            data["trace_mode"] = "compact"
        if can_explain and r.reason != "PROJECTED":
            step["before"] = prefix(d, history[:i], resolve=resolve and d.graph.complete)
        steps.append(step)
    data["steps"] = tuple(steps)
    if can_explain and out.final and not any(r.reason == "PROJECTED" for r in out.records):
        data["terminal"] = prefix(d, history, resolve=resolve and d.graph.complete)
    return data


def plain(obj):
    """Serialize rationals as exact text and bills with named axes."""
    if type(obj) is F:
        try:
            return str(obj)
        except ValueError:
            return {"rational_hex": [hex(obj.numerator), hex(obj.denominator)]}
    if type(obj) is int and obj.bit_length() > 2000:
        try:
            str(obj)
        except ValueError:
            return {"integer_hex": hex(obj)}
    if type(obj) is Bill:
        return plain(obj._asdict())
    if isinstance(obj, dict):
        return {k: plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    return obj
