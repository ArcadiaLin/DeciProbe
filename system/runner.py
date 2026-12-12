"""Synchronous wave dispatcher. Policies never receive the replay bundle or backend."""

import json
from dataclasses import asdict, is_dataclass
from math import fsum
from pathlib import Path

from .catalog import BudgetLedger, Catalog
from .contracts import Decision, Proposal, QueryContract, ReplayBundle, RunOutcome, WaveTrace
from .layer1.partitions import (
    ActionBucketPartition,
    FrozenGroups,
    LengthComplexityPartition,
    QuantilePartition,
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
)
from .layer3.admission import MarginalAdmission, QueryConstraints
from .layer3.calibration import FrozenPlatt, RawProbability
from .layer3.gates import ExistenceGate, SelectiveVerifyGate
from .layer3.policies import (
    AdaptiveWaveJoint,
    ProbeThenFreeze,
    StaticGroups,
    StaticS0,
    StaticScore,
    WavePolicy,
)
from .layer3.state import ControllerState
from .layer3.voi import ConditionalCost
from .registry import Registry

registry = Registry()
for component in (
    StaticS0,
    StaticGroups,
    StaticScore,
    ProbeThenFreeze,
    AdaptiveWaveJoint,
    ActionBucketPartition,
    FrozenGroups,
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
    MarginalAdmission,
    QueryConstraints,
    ConditionalCost,
    ScoreVecView,
):
    registry.register(component.__name__, component)


def _queue(state, catalog, ledger, cid, tier, parents, source):
    action = catalog.point[tier, cid]
    if action.key in catalog.paid:
        return
    for parent in parents:
        state.verify(action, parent)
    ledger.commit(action.key, catalog.estimate(action))
    state.update(Decision(cid, None, source, parents, False, parents))


def _apply_group(a, obs, state, catalog, ledger, codec, estimator, s1, s2):
    thresholds = state.memory.get("thresholds")
    if obs.invalid:
        indices = range(len(a.members))
    elif a.kind == "S1":
        gate = ExistenceGate(thresholds[0]) if thresholds and len(thresholds) == 1 else s1
        p = estimator.estimate(codec.decode((obs,)), a, catalog)
        indices = gate.decide(p, len(a.members))
    else:
        gate = SelectiveVerifyGate(*thresholds) if thresholds and len(thresholds) == 2 else s2
        indices = gate.decide(*codec.decode((obs,)))
    follow = []
    for j, x in enumerate(a.members):
        point = catalog.point[a.tier, x]
        if point.key in catalog.paid or state.decisions[x].source in ("rule", "S0"):
            continue
        if j in indices:
            _queue(state, catalog, ledger, x, a.tier, (a.key,), a.kind + ":pending")
            follow.append(point.key)
        else:
            state.update(Decision(x, 0.0, a.kind + ":closed", (a.key,), False))
    state.fallbacks[a.key] = tuple(follow)


def _apply_scores(a, state, catalog, ledger, codec, estimator):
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
            _queue(state, catalog, ledger, cid, a.tier, keys, "S4:pending")
        else:
            state.update(Decision(cid, estimator.estimate(p, a, catalog), "S4", keys))


def _reserve(proposal, state, catalog, ledger, contract, positive):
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
        if a.kind == "S4" and not catalog.admissions.get("S4"):
            raise PermissionError("S4 not admitted")
        followup = 0.0
        if a.kind in ("S1", "S2"):
            if covered.intersection(a.members):
                rejected.append((a.key, "overlap in wave"))
                continue
            points = [catalog.point[a.tier, x] for x in a.members]
            fresh = [
                p
                for p in points
                if p.key not in catalog.paid
                and p.key not in state.pending
                and state.decisions[p.members[0]].source not in ("rule", "S0")
            ]
            known = any(
                p.key in catalog.paid
                and (state.decisions[p.members[0]].probability or 0) >= positive
                and contract.gain(state.decisions[p.members[0]].probability or 0) >= 0
                for p in points
            )
            if not fresh or len(a.members) == 1 or (a.kind == "S1" and known):
                state.requested.add(a.key)
                rejected.append(
                    (a.key, "no residual" if not fresh else "singleton or already open")
                )
                for p in fresh:
                    state.pending[p.key] = p
                    ledger.commit(p.key, catalog.estimate(p))
                continue
            if a.kind == "S2" and not contract.allow_prior:
                followup = min(catalog.estimate(p) for p in fresh)
        if not ledger.reserve(a.key, catalog.estimate(a), followup):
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
    codecs=None,
    forecast=None,
    checker="QueryConstraints",
    curves=None,
) -> RunOutcome:
    policy = registry.build(policy)
    partitioner = registry.build(partitioner)
    assembler = registry.build(assembler)
    s1 = registry.build(s1_gate)
    s2 = registry.build(s2_gate)
    estimator = registry.build(estimator)
    admission = registry.build(admission)
    combiner = registry.build(combiner)
    score_view = registry.build(score_view)
    checker = registry.build(checker)
    codecs = {
        "S0": S0_Pointwise(),
        "S1": S1_Existence(),
        "S2": S2_Witness(),
        "S4": S4_Score1D(combiner),
        **(codecs or {}),
    }
    backend = backend if backend is not None else ReplayBackend(bundle)
    catalog = Catalog(
        bundle.actions,
        rates=bundle.rates,
        calibration=bundle.calibration,
        admissions=admissions,
        curves=curves,
        bucket_specs=bundle.bucket_specs,
    )
    ledger = BudgetLedger(contract.budget)
    items = {c.candidate_id: c for c in bundle.candidates}
    partitions = partitioner.partition(
        bundle.candidates, {x: dict(c.features) for x, c in items.items()}, catalog
    )
    state = ControllerState(
        items, partitions, contract.budget, assembler, score_view, estimator, s1, s2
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
            "s1": s1,
            "s2": s2,
            "combiner": combiner,
            "backend": backend,
            "rule": rule_view,
            "positive": positive,
            "admissions": admissions,
            "calibration": bundle.calibration,
        }.items()
    )
    traces = []
    if rule_view:
        for c in bundle.candidates:
            d = rule_view.provide(c, None, catalog)
            if d is not None:
                state.update(d)
    state.returned = admission.admit(state, contract)
    reason = "complete"
    while True:
        state.available = ledger.available
        if contract.limit == 0:
            reason = "zero limit"
            break
        verifying = bool(state.pending)
        if verifying:
            proposal = Proposal(
                tuple(state.pending.values())[: contract.wave_size], "pointwise verification"
            )
        else:
            proposal = policy.propose_wave(state, catalog, contract)
        if not proposal.actions:
            reason = proposal.reason or "complete"
            if reason == "infeasible":
                state.approved = False
            elif reason == "unknown utility":
                state.approved = None
            break
        estimate = proposal.estimate or forecast
        if (
            contract.has_floor
            and not verifying
            and (state.wave == 0 or proposal.estimate is not None)
        ):
            value = (
                None
                if estimate is None
                else (estimate.paired_delta if contract.epsilon is not None else estimate.utility)
            )
            if value is None:
                reason = "unknown utility"
                break
            if checker.select([estimate], state, contract) is None:
                reason = "infeasible"
                state.approved = False
                break
            state.approved = True
        before = len(state.requested)
        actions, rejected = _reserve(proposal, state, catalog, ledger, contract, positive)
        reserved = ledger.balance
        ledger.dispatch()
        observations = backend.execute(actions) if actions else ()
        if tuple(o.key for o in observations) != tuple(a.key for a in actions):
            raise ValueError("backend did not fulfill dispatched wave")
        for a, o in zip(actions, observations, strict=True):
            ledger.settle(a.key, a.cost)
            ledger.release(a.key)
            catalog.record(o)
            state.requested.add(a.key)
        for a, o in zip(actions, observations, strict=True):
            codec = codecs[a.kind]
            if a.kind == "S0":
                cid = a.members[0]
                parents = state.pop_pending(a.key)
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
                _apply_scores(a, state, catalog, ledger, codec, estimator)
            else:
                _apply_group(a, o, state, catalog, ledger, codec, estimator, s1, s2)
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
            )
        )
        state.updates.clear()
        state.wave += 1
        if len(state.requested) == before:
            reason = (
                "budget exhausted"
                if any(r == "insufficient balance" for _, r in rejected)
                else "no progress"
            )
            break
    cost = fsum(ledger.charges.values())
    feasible = state.approved if contract.has_floor else cost <= contract.budget + 1e-12
    if reason in ("no coverage", "S4 not admitted", "no progress"):
        feasible = False
    if reason == "budget exhausted" and contract.has_floor:
        feasible = None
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
        components=components,
    )


def _describe(component):
    if isinstance(component, (dict, tuple, float)) or component is None:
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
