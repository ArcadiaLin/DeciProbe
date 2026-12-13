"""Synchronous wave dispatcher. Policies never receive the replay bundle or backend."""

import json
from dataclasses import asdict, is_dataclass
from math import fsum
from pathlib import Path

from .catalog import BudgetLedger, Catalog
from .contracts import (
    Decision,
    Proposal,
    QueryContract,
    ReplayBundle,
    ReservationMode,
    RunOutcome,
    UnfulfilledCommitment,
    VerificationOrder,
    WaveTrace,
)
from .layer1.partitions import (
    ActionBucketPartition,
    FrozenGroups,
    LengthComplexityPartition,
    QuantilePartition,
    ResidualFrozenGroups,
    SinglePartition,
    SparseClusterPartition,
    ZeroBucketPartition,
)
from .layer1.views import ScoreVecView
from .layer2.backends.base import ExecutionBackend
from .layer2.backends.replay import ReplayBackend
from .layer2.structures import (
    S0_Pointwise,
    S1_Existence,
    S2_Witness,
    S4_Score1D,
    StrictOrderConvolution,
    UtilityBoundaryConvolution,
)
from .layer3 import certification
from .layer3.admission import FixedCutoffAdmission, MarginalAdmission, QueryConstraints
from .layer3.baselines import (
    BandCascade,
    ProbeSelectFreeze,
    ProxyCascade,
    QuotaScan,
    TierFirstThenStructure,
)
from .layer3.calibration import FrozenPlatt, RawProbability
from .layer3.closure import ClosureSpec
from .layer3.controls import AdmissionSpec, ControlRuntime, RuntimeControls, SpotAuditSpec
from .layer3.forecast import EmpiricalForecast, EmpiricalVOI
from .layer3.gates import ExistenceGate, SelectiveVerifyGate
from .layer3.online import (
    CrossPartitionPolicy,
    IPWPlattEstimator,
    OnlineCalibrationPolicy,
    OnlinePartitionSelector,
)
from .layer3.policies import (
    AdaptiveWaveJoint,
    GlobalWaveJoint,
    ProbeThenFreeze,
    StaticGroups,
    StaticS0,
    StaticScore,
    WavePolicy,
)
from .layer3.state import ControllerState
from .layer3.valuation import EscalationBin, PairedEscalationVOI, PointwiseVOI, _replacement_gain
from .layer3.voi import ActionFeasibility, ConditionalCost, DensityAwareGroupCost, GroupRiskStats
from .registry import Registry
from .trace_audit import TraceAuditReport, audit_trace

registry = Registry()
for component in (
    EmpiricalForecast,
    EmpiricalVOI,
    BandCascade,
    ProxyCascade,
    QuotaScan,
    ProbeSelectFreeze,
    TierFirstThenStructure,
    AdmissionSpec,
    ClosureSpec,
    RuntimeControls,
    CrossPartitionPolicy,
    IPWPlattEstimator,
    OnlineCalibrationPolicy,
    OnlinePartitionSelector,
    SpotAuditSpec,
    StaticS0,
    StaticGroups,
    StaticScore,
    ProbeThenFreeze,
    AdaptiveWaveJoint,
    GlobalWaveJoint,
    EscalationBin,
    PairedEscalationVOI,
    PointwiseVOI,
    ActionBucketPartition,
    FrozenGroups,
    ResidualFrozenGroups,
    SinglePartition,
    QuantilePartition,
    ZeroBucketPartition,
    LengthComplexityPartition,
    SparseClusterPartition,
    ExistenceGate,
    SelectiveVerifyGate,
    FrozenPlatt,
    RawProbability,
    StrictOrderConvolution,
    UtilityBoundaryConvolution,
    FixedCutoffAdmission,
    MarginalAdmission,
    QueryConstraints,
    ActionFeasibility,
    ConditionalCost,
    DensityAwareGroupCost,
    GroupRiskStats,
    ScoreVecView,
):
    registry.register(component.__name__, component)


def _enqueue_pending(state, catalog, cid, tier, parents, source):
    action = catalog.point[tier, cid]
    if action.key in catalog.paid:
        return None
    for parent in parents:
        state.verify(action, parent)
    state.update(Decision(cid, None, source, parents, False, parents))
    return action


def _commit_followups(actions, catalog, ledger, reservation_mode: ReservationMode):
    if reservation_mode == "best_effort":
        return
    for p in sorted(actions, key=lambda act: (catalog.estimate(act), act.members[0])):
        ledger.commit(p.key, catalog.estimate(p))


def _apply_group(a, obs, state, catalog, ledger, codec, estimator, s1, s2, reservation_mode):
    thresholds = state.memory.get("thresholds")
    member_hints: dict[int, float] = {}
    if obs.invalid:
        indices = range(len(a.members))
    elif a.kind == "S1":
        gate = ExistenceGate(thresholds[0]) if thresholds and len(thresholds) == 1 else s1
        p = estimator.estimate(codec.decode((obs,)), a, catalog)
        indices = gate.decide(p, len(a.members))
        if indices:
            m_eff = max(
                1,
                sum(1 for x in a.members if state.decisions[x].source not in ("rule", "S0")),
            )
            p_clamped = max(0.0, min(1.0, float(p)))
            p_each = 1.0 - ((1.0 - p_clamped) ** (1.0 / m_eff))
            for j in indices:
                member_hints[j] = p_each
    else:
        gate = SelectiveVerifyGate(*thresholds) if thresholds and len(thresholds) == 2 else s2
        p_none, p_only, p_multi = codec.decode((obs,))
        indices = gate.decide(p_none, p_only, p_multi)
        m_all = max(1, len(a.members))
        for j in indices:
            if j < len(p_only):
                member_hints[j] = min(
                    1.0, max(0.0, float(p_only[j]) + float(p_multi) / m_all)
                )
    follow = []
    queued_actions = []
    for j, x in enumerate(a.members):
        point = catalog.point[a.tier, x]
        if point.key in catalog.paid or state.decisions[x].source in ("rule", "S0"):
            continue
        if j in indices:
            if j in member_hints:
                state.pending_priors[x] = member_hints[j]
            act = _enqueue_pending(state, catalog, x, a.tier, (a.key,), a.kind + ":pending")
            if act is not None:
                queued_actions.append(act)
            follow.append(point.key)
        else:
            state.pending_priors.pop(x, None)
            state.update(Decision(x, 0.0, a.kind + ":closed", (a.key,), False))
    _commit_followups(queued_actions, catalog, ledger, reservation_mode)
    state.fallbacks[a.key] = tuple(follow)


def _apply_scores(a, state, catalog, ledger, codec, estimator, reservation_mode):
    queued_actions = []
    for cid in a.members:
        if state.decisions[cid].source != "prior":
            continue
        entities = state.candidates[cid].entities
        if not all((a.tier, e) in catalog.entities for e in entities):
            continue
        keys = tuple(catalog.entities[a.tier, e].key for e in entities)
        if not all(k in catalog.paid for k in keys):
            continue
        obs = tuple(catalog.paid[k] for k in keys)
        p, tie = (None, True) if any(o.invalid for o in obs) else codec.decode(obs)
        if tie:
            if p is not None:
                state.pending_priors[cid] = float(estimator.estimate(p, a, catalog))
            act = _enqueue_pending(state, catalog, cid, a.tier, keys, "S4:pending")
            if act is not None:
                queued_actions.append(act)
        else:
            state.pending_priors.pop(cid, None)
            state.update(Decision(cid, estimator.estimate(p, a, catalog), "S4", keys))
    _commit_followups(queued_actions, catalog, ledger, reservation_mode)


def _bucket_posterior_hint(cid: str, state) -> float | None:
    post = state.memory.get("partition_posteriors")
    if not post:
        return None
    for b_name, ids in state.partitions.items():
        if cid in ids and b_name in post:
            return float(post[b_name])
    return None


def _pending_item_risk(action, state, contract) -> float:
    cid = action.members[0]
    p = state.candidates[cid].prior
    if p is None:
        p = state.pending_priors.get(cid)
    if p is None:
        p = _bucket_posterior_hint(cid, state)
    if p is None:
        p = 0.5
    r, f, n = contract.weights
    return min((r + n) * p, f * (1.0 - p))


def _pending_confirmation_gain(action, state, contract) -> float:
    cid = action.members[0]
    p = state.pending_priors.get(cid)
    if p is None:
        p = state.candidates[cid].prior
    if p is None:
        p = _bucket_posterior_hint(cid, state)
    if p is None:
        p = 0.5
    if contract.limit == 0:
        return 0.0
    mu = _replacement_gain(cid, state, contract)
    r, _f, n = contract.weights
    return float(p) * max(0.0, float(r + n) - mu)


def _propose_verification(
    state, catalog, ledger, contract, verification_order: VerificationOrder, wave_unfulfilled: list
) -> Proposal:
    for act in list(state.pending.values()):
        if act.key in ledger.committed:
            prior = ledger.committed[act.key]
            est = catalog.estimate(act)
            avail_for = ledger.available + prior
            if est > avail_for + 1e-12:
                uf = UnfulfilledCommitment(
                    act.key,
                    act.members[0],
                    prior,
                    est,
                    max(0.0, avail_for),
                    "prediction overspend",
                )
                wave_unfulfilled.append(uf)
                state.unfulfilled.append(uf)
                state.unverified[act.members[0]] = "prediction overspend"
                ledger.release(act.key)
    committed_exec = [a for a in state.pending.values() if a.key in ledger.committed]
    committed_keys = {a.key for a in committed_exec}
    optional_exec = [
        a
        for a in state.pending.values()
        if a.key not in committed_keys and catalog.estimate(a) <= ledger.available + 1e-12
    ]
    if verification_order == "cheapest_first":
        optional_exec.sort(key=lambda a: (catalog.estimate(a), a.members[0]))
    elif verification_order == "gain_per_cost":
        optional_exec.sort(
            key=lambda a: (
                -_pending_item_risk(a, state, contract) / max(catalog.estimate(a), 1e-12),
                catalog.estimate(a),
                a.members[0],
            )
        )
    elif verification_order == "posterior_gain_per_cost":
        optional_exec.sort(
            key=lambda a: (
                -_pending_confirmation_gain(a, state, contract) / max(catalog.estimate(a), 1e-12),
                catalog.estimate(a),
                a.members[0],
            )
        )
    exec_keys = committed_keys | {a.key for a in optional_exec}
    for a in state.pending.values():
        if a.key not in exec_keys:
            state.unverified.setdefault(a.members[0], "insufficient balance")
    ordered = committed_exec + optional_exec
    return Proposal(tuple(ordered[: contract.wave_size]), "pointwise verification")


def _reserve(
    proposal, state, catalog, ledger, contract, feasibility, reservation_mode, wave_unfulfilled
):
    selected = []
    rejected = []
    covered = set()
    for a in proposal.actions:
        if catalog.actions.get(a.key) != a:
            raise PermissionError("action was not registered")
        if a.key in state.requested:
            rejected.append((a.key, "already requested"))
            continue
        if len(selected) >= contract.wave_size:
            break
        if a.kind in ("S1", "S2") and covered.intersection(a.members):
            rejected.append((a.key, "overlap in wave"))
            continue
        prior_commit = ledger.committed.get(a.key, 0.0)
        res = feasibility.check(
            a, state, catalog, contract, available=ledger.available, prior_commitment=prior_commit
        )
        if res.reason == "S4 not admitted":
            raise PermissionError("S4 not admitted")
        if res.reason in ("no residual", "singleton or already open"):
            state.requested.add(a.key)
            rejected.append((a.key, res.reason))
            for p in res.fresh_followups:
                state.pending[p.key] = p
            _commit_followups(res.fresh_followups, catalog, ledger, reservation_mode)
            continue
        if not res.feasible:
            if prior_commit > 0:
                uf = UnfulfilledCommitment(
                    a.key,
                    a.members[0],
                    prior_commit,
                    res.immediate_cost,
                    max(0.0, ledger.available + prior_commit),
                    "prediction overspend",
                )
                wave_unfulfilled.append(uf)
                state.unfulfilled.append(uf)
                ledger.release(a.key)
            if a.key in state.pending and res.reason == "insufficient balance":
                state.unverified.setdefault(a.members[0], "insufficient balance")
            rejected.append((a.key, res.reason))
            continue
        if not ledger.reserve(a.key, res.immediate_cost, res.commit_cost):
            if a.key in state.pending:
                state.unverified.setdefault(a.members[0], "insufficient balance")
            rejected.append((a.key, "insufficient balance"))
            continue
        selected.append(a)
        if a.kind != "S4":
            covered.update(a.members)
    return tuple(selected), tuple(rejected)


def run(
    contract: QueryContract,
    policy: WavePolicy | str | dict,
    bundle: ReplayBundle,
    *,
    backend: ExecutionBackend | None = None,
    partitioner="SinglePartition",
    assembler="FrozenGroups",
    s1_gate="ExistenceGate",
    s2_gate="SelectiveVerifyGate",
    estimator="FrozenPlatt",
    admission="MarginalAdmission",
    combiner="StrictOrderConvolution",
    admissions=None,
    rule_view=None,
    score_view="ScoreVecView",
    positive=0.95,
    reservation_mode: ReservationMode = "lock_min_followup",
    verification_order: VerificationOrder = "insertion",
    feasibility: ActionFeasibility | str | dict | None = None,
    codecs=None,
    forecast=None,
    checker="QueryConstraints",
    curves=None,
    controls=None,
) -> RunOutcome:
    if verification_order not in (
        "insertion",
        "cheapest_first",
        "gain_per_cost",
        "posterior_gain_per_cost",
    ):
        raise ValueError(f"unknown verification_order {verification_order!r}")
    policy = registry.build(policy)
    partitioner = registry.build(partitioner)
    assembler = registry.build(assembler)
    s1 = registry.build(s1_gate)
    s2 = registry.build(s2_gate)
    estimator = registry.build(estimator)
    admission = registry.build(admission)
    if (
        isinstance(policy, QuotaScan)
        and policy.stopping == "heuristic"
        and policy.threshold > 0
        and type(admission) is MarginalAdmission
    ):
        admission = FixedCutoffAdmission(policy.threshold)
    combiner = registry.build(combiner)
    if isinstance(combiner, UtilityBoundaryConvolution) and combiner.threshold is None:
        r_tp, l_fp, l_fn = contract.weights
        denom = float(r_tp + l_fp + l_fn)
        combiner = combiner.with_threshold((float(l_fp) / denom) if denom > 0 else 0.5)
    score_view = registry.build(score_view)
    checker = registry.build(checker)
    controls = registry.build(controls)
    if isinstance(controls, dict):
        controls = RuntimeControls(**controls)
    feas = (
        registry.build(feasibility)
        if feasibility is not None
        else ActionFeasibility(positive=positive, reservation_mode=reservation_mode)
    )
    reservation_mode = feas.reservation_mode
    codecs = {
        "S0": S0_Pointwise(),
        "S1": S1_Existence(),
        "S2": S2_Witness(),
        "S4": S4_Score1D(combiner),
        **(codecs or {}),
    }
    backend = backend if backend is not None else ReplayBackend(bundle)
    budget_mode = getattr(backend, "budget_mode", "replay_estimate")
    if budget_mode == "measured_bounded" and curves:
        raise ValueError("cannot replace certified cost bounds")
    catalog = Catalog(
        bundle.actions,
        rates=bundle.rates,
        calibration=bundle.calibration,
        admissions=admissions,
        curves=curves,
        bucket_specs=bundle.bucket_specs,
        feature_costs=bundle.feature_costs,
    )
    ledger = BudgetLedger(contract.budget)
    items = {c.candidate_id: c for c in bundle.candidates}
    partitions = partitioner.partition(
        bundle.candidates, {x: dict(c.features) for x, c in items.items()}, catalog
    )
    state = ControllerState(
        items, partitions, contract.budget, assembler, score_view, estimator, s1, s2, feas
    )
    components = tuple(
        (slot, _describe(component))
        for slot, component in {
            "policy": policy,
            "partitioner": partitioner,
            "assembler": assembler,
            "estimator": estimator,
            "admission": admission,
            "checker": checker,
            "feasibility": feas,
            "reservation_mode": reservation_mode,
            "verification_order": verification_order,
            "s1": s1,
            "s2": s2,
            "combiner": combiner,
            "backend": backend,
            "rule": rule_view,
            "positive": feas.positive,
            "admissions": admissions,
            "calibration": bundle.calibration,
        }.items()
    )
    traces = []
    state.memory["score_decoder"] = codecs["S4"]
    state.memory["partition_builder"] = registry.build
    state.memory["default_partition_candidates"] = (
        ("single", SinglePartition(), ()),
        ("bm25_z4", ZeroBucketPartition("bm25", 4), ("bm25",)),
        ("keyword_z4", ZeroBucketPartition("keyword_overlap", 4), ("keyword_overlap",)),
        ("tfidf_z4", ZeroBucketPartition("tfidf_cos", 4), ("tfidf_cos",)),
        ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
    )
    runtime = None
    if controls is not None:
        runtime = ControlRuntime(controls, state, catalog, contract, estimator, codecs)
        runtime.initialize()
        components += (("controls", _describe(controls)),)

    def materialize(a):
        _apply_scores(a, state, catalog, ledger, codecs["S4"], estimator, reservation_mode)

    if rule_view:
        for c in bundle.candidates:
            d = rule_view.provide(c, None, catalog)
            if d is not None:
                state.update(d)
    if hasattr(policy, "prepare"):
        policy.prepare(state, catalog, contract)
    state.returned = admission.admit(state, contract)
    reason = "complete"
    while True:
        state.available = ledger.available
        if contract.limit == 0:
            reason = "zero limit"
            break
        wave_unfulfilled: list[UnfulfilledCommitment] = []
        if runtime:
            runtime.refresh_before_wave(ledger, materialize)
        verifying = False
        proposal = None
        if state.pending:
            ver_prop = _propose_verification(
                state, catalog, ledger, contract, verification_order, wave_unfulfilled
            )
            if ver_prop.actions:
                proposal = ver_prop
                verifying = True
        if proposal is None and runtime:
            proposal = runtime.propose_control_wave(ledger, materialize)
        if proposal is None:
            if runtime:
                state.memory["active_closure"] = (
                    runtime.closure_engine if runtime.closure_active else None
                )
            proposal = (
                runtime.propose_policy_wave(policy)
                if runtime
                else policy.propose_wave(state, catalog, contract)
            )
        if not proposal.actions and wave_unfulfilled:
            proposal = Proposal(
                tuple(list(state.pending.values())[: contract.wave_size]),
                "pointwise verification",
            )
            verifying = True
        if not proposal.actions:
            state.queued_auxiliary.clear()
            reason = proposal.reason or "complete"
            if state.pending and reason == "complete":
                reason = "budget exhausted"
            if reason == "infeasible":
                state.approved = False
            elif reason == "unknown utility":
                state.approved = None
            break
        estimate = proposal.estimate or forecast
        if (
            contract.has_floor
            and not verifying
            and not (runtime and runtime.wave_purpose in ("probe", "audit", "repair"))
            and (state.approved is None or proposal.estimate is not None)
        ):
            value = (
                None
                if estimate is None
                else (estimate.paired_delta if contract.epsilon is not None else estimate.utility)
            )
            if value is None:
                state.queued_auxiliary.clear()
                reason = "unknown utility"
                break
            if checker.select([estimate], state, contract) is None:
                state.queued_auxiliary.clear()
                reason = "infeasible"
                state.approved = False
                break
            state.approved = True
        before = len(state.requested)
        queued_aux = list(state.queued_auxiliary)
        state.queued_auxiliary.clear()
        wave_aux_charges: list[tuple[str, float]] = []
        for aux_key, aux_cost in queued_aux:
            if aux_cost == 0.0:
                if aux_key.startswith("feature:"):
                    catalog.mark_materialized(aux_key.removeprefix("feature:"))
                continue
            if ledger.reserve_auxiliary(aux_key, aux_cost):
                wave_aux_charges.append((aux_key, aux_cost))
        actions, rejected = _reserve(
            proposal, state, catalog, ledger, contract, feas, reservation_mode, wave_unfulfilled
        )
        reserved = ledger.balance
        ledger.dispatch()
        observations = backend.execute(actions) if actions else ()
        if tuple(o.key for o in observations) != tuple(a.key for a in actions):
            raise ValueError("backend did not fulfill dispatched wave")
        for aux_key, aux_cost in wave_aux_charges:
            ledger.settle(aux_key, aux_cost)
            if aux_key.startswith("feature:"):
                catalog.mark_materialized(aux_key.removeprefix("feature:"))
        for a, o in zip(actions, observations, strict=True):
            if (o.card_seconds is not None) != budget_mode.startswith("measured"):
                raise ValueError("backend measurement does not match budget mode")
            ledger.settle(a.key, a.cost if o.card_seconds is None else o.card_seconds)
            catalog.record(o)
            state.requested.add(a.key)
        for a, o in zip(actions, observations, strict=True):
            ledger.release(a.key)
            codec = codecs[a.kind]
            if a.kind == "S0":
                cid = a.members[0]
                parents = state.pop_pending(a.key)
                if runtime:
                    parents = tuple(
                        sorted(set(parents) | set(runtime.trigger_parents.pop(a.key, ())))
                    )
                state.unverified.pop(cid, None)
                state.pending_priors.pop(cid, None)
                p = None if o.invalid else estimator.estimate(codec.decode((o,)), a, catalog)
                state.update(
                    Decision(
                        cid,
                        p,
                        "invalid" if o.invalid else "S0",
                        (a.key,),
                        not o.invalid,
                        parents,
                    )
                )
            elif a.kind == "S4":
                if runtime and runtime.defer_s4_materialization:
                    runtime.note_deferred_s4(a.key)
                else:
                    materialize(a)
            else:
                _apply_group(
                    a, o, state, catalog, ledger, codec, estimator, s1, s2, reservation_mode
                )
        if hasattr(policy, "after_wave"):
            policy.after_wave(state, catalog, contract)
        if runtime:
            runtime.on_wave_settled(proposal, actions, ledger, materialize)
        state.returned = admission.admit(state, contract)
        traces.append(
            WaveTrace(
                state.wave,
                proposal.reason,
                tuple(a.key for a in proposal.actions),
                actions,
                observations,
                tuple(state.updates.values()),
                state.returned,
                reserved,
                ledger.balance,
                rejected,
                estimate,
                tuple(state.pending),
                state.memory.pop("alternatives", ()),
                state.memory.get("pilot_ratio"),
                state.memory.get("thresholds"),
                tuple(wave_unfulfilled),
                purpose=runtime.wave_purpose if runtime else "",
                control_log=tuple(runtime.wave_log) if runtime else (),
                auxiliary_charges=tuple(wave_aux_charges),
            )
        )
        state.updates.clear()
        state.wave += 1
        if getattr(backend, "breached", False):
            reason = "bound violated"
            break
        if len(state.requested) == before and not wave_aux_charges:
            reason = (
                "budget exhausted"
                if any(r == "insufficient balance" for _, r in rejected)
                else "no progress"
            )
            break
    for act_key, prior in list(ledger.committed.items()):
        act = catalog.actions[act_key]
        est = catalog.estimate(act)
        avail_for = max(0.0, ledger.available + prior)
        uf_reason = "prediction overspend" if est > avail_for + 1e-12 else f"terminated ({reason})"
        state.unfulfilled.append(
            UnfulfilledCommitment(act_key, act.members[0], prior, est, avail_for, uf_reason)
        )
        state.unverified.setdefault(act.members[0], uf_reason)
        ledger.release(act_key)
    unresolved = dict(state.unverified)
    for act in state.pending.values():
        unresolved.setdefault(
            act.members[0], "insufficient balance" if reason == "budget exhausted" else reason
        )
    unverified_reasons = tuple(sorted(unresolved.items()))
    cost = fsum(ledger.charges.values())
    feasible = state.approved if contract.has_floor else cost <= contract.budget + 1e-12
    if reason in ("no coverage", "S4 not admitted", "no progress", "bound violated"):
        feasible = False
    if reason == "unknown utility" or (reason == "budget exhausted" and contract.has_floor):
        feasible = None
    if "calibration_records" in state.memory:
        components += (
            (
                "calibration_records",
                json.dumps(
                    [asdict(r) for r in state.memory["calibration_records"]], sort_keys=True
                ),
            ),
        )
    if "partition_selection" in state.memory:
        components += (
            (
                "partition_selection",
                json.dumps(asdict(state.memory["partition_selection"]), sort_keys=True),
            ),
        )
    if callable(getattr(backend, "provenance", None)):
        components += backend.provenance()
    if runtime:
        components += (("control_stats", json.dumps(runtime.summary(ledger), sort_keys=True)),)
    return RunOutcome(
        contract,
        state.returned,
        tuple(state.decisions.values()),
        tuple(traces),
        cost,
        reason,
        feasible,
        bundle.provenance,
        tuple(state.pending),
        budget_mode=budget_mode,
        components=components,
        unfulfilled=tuple(state.unfulfilled),
        unverified_reasons=unverified_reasons,
    )


def audit_frozen(outcome, bundle, spec, *, backend=None, estimator=None, budget=None, curves=None):
    """Audit an immutable selection with a separate ledger for its residual budget."""
    total = outcome.contract.budget if budget is None else budget
    catalog = Catalog(bundle.actions, calibration=bundle.calibration, curves=curves)
    ledger = BudgetLedger(max(0.0, total - outcome.cost))
    return certification.audit_frozen(
        outcome,
        bundle,
        spec,
        cat=catalog,
        ledger=ledger,
        backend=backend if backend is not None else ReplayBackend(bundle),
        estimator=estimator,
        budget=total,
    )


def _describe(component):
    if isinstance(component, (dict, tuple, float, str)) or component is None:
        return json.dumps(component, sort_keys=True, default=str)
    if is_dataclass(component):
        return type(component).__name__ + json.dumps(
            asdict(component), sort_keys=True, default=lambda obj: type(obj).__name__
        )
    return type(component).__name__


def _trace_json(outcome):
    doc = asdict(outcome)
    if doc["contract"]["budget"] == float("inf"):
        doc["contract"]["budget"] = None
    return json.dumps(doc, ensure_ascii=False, allow_nan=False)


def export_trace(outcome, path):
    Path(path).write_text(_trace_json(outcome) + "\n", encoding="utf-8")


def verify_trace(path, policy, bundle, **components):
    """Re-run independently, then compare every wave, including decisions and charges."""
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    audit_trace(
        saved,
        bundle,
        curves=components.get("curves"),
        reservation_mode=components.get("reservation_mode"),
    )
    args = dict(saved["contract"])
    if args["budget"] is None:
        args["budget"] = float("inf")
    args["weights"] = tuple(args["weights"])
    fresh = run(QueryContract(**args), policy, bundle, **components)
    actual = json.loads(_trace_json(fresh))
    for i, (a, b) in enumerate(zip(actual["traces"], saved["traces"], strict=True)):
        if a != b:
            raise ValueError(f"replay diverged at wave {i}")
    if actual != saved:
        raise ValueError("replay configuration or final outcome differs")
    return fresh


__all__ = [
    "TraceAuditReport",
    "audit_frozen",
    "audit_trace",
    "export_trace",
    "registry",
    "run",
    "verify_trace",
]
