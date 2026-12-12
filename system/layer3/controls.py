"""Layer-3 runtime controls: universal admission (declared/probe/deny), spot audit, and repair."""

import hashlib
import json
from dataclasses import dataclass, field
from math import exp, fsum, isfinite, lgamma, log
from typing import Any, Literal

from ..contracts import ActionSpec, Decision, Proposal, RunOutcome
from .closure import ClosureSpec, RelationClosureEngine
from .policies import StaticGroups, StaticS0, StaticScore

AdmissionMode = Literal["declared", "probe", "deny"]


def clopper_pearson_ucb(violations: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on binomial violation rate."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if trials <= 0 or violations >= trials:
        return 1.0
    alpha = 1.0 - confidence
    if violations <= 0:
        return 1.0 - (alpha ** (1.0 / trials))

    def binom_cdf(p: float) -> float:
        if p <= 0.0:
            return 1.0
        if p >= 1.0:
            return 0.0
        lp = log(p)
        lq = log(1.0 - p)
        ln_n = lgamma(trials + 1)
        terms = [
            exp(ln_n - lgamma(j + 1) - lgamma(trials - j + 1) + j * lp + (trials - j) * lq)
            for j in range(violations + 1)
        ]
        return fsum(terms)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if binom_cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _full_action_cost(action: ActionSpec, catalog) -> float:
    curve = catalog.curves.get((action.tier, action.kind))
    val = float(curve(action.tokens)) if curve is not None else float(action.cost)
    if not isfinite(val) or val < 0:
        raise ValueError(f"invalid full action cost {val} for {action.key}")
    return val


def _pending_risk(action: ActionSpec, state, contract) -> float:
    cid = action.members[0]
    p = state.candidates[cid].prior
    if p is None:
        p = 0.5
    r, f, n = contract.weights
    return min((r + n) * p, f * (1.0 - p))


@dataclass(frozen=True)
class AdmissionSpec:
    """Admission rule for a non-default mechanism ('closure', 'S4', 'S1', 'S2', 'groups', or 'S2:tier:k')."""

    target: str
    mode: AdmissionMode = "deny"
    basis: str = ""
    probe_tier: str | None = None
    reference_tier: str | None = None
    sample_size: int = 6
    min_valid: int = 1
    max_violation_rate: float = 0.0
    max_violation_ucb: float | None = None
    confidence: float = 0.95
    max_cost_ratio: float = 0.95
    max_fallback_rate: float = 1.0
    audit_closed: bool = True
    seed: int = 20261212
    fallback_to_s0: bool = True

    def __post_init__(self):
        if not self.target:
            raise ValueError("AdmissionSpec.target must be non-empty")
        if self.mode not in ("declared", "probe", "deny"):
            raise ValueError(f"unknown admission mode {self.mode!r}")
        if self.sample_size < 1 or self.min_valid < 0:
            raise ValueError("invalid sample_size or min_valid")
        if not 0.0 <= self.max_violation_rate <= 1.0 or not 0.0 < self.confidence < 1.0:
            raise ValueError("invalid violation rate or confidence")
        if self.max_violation_ucb is not None and not 0.0 <= self.max_violation_ucb <= 1.0:
            raise ValueError("invalid max_violation_ucb")
        if self.max_cost_ratio <= 0 or not 0.0 <= self.max_fallback_rate <= 1.0:
            raise ValueError("invalid max_cost_ratio or max_fallback_rate")


@dataclass(frozen=True)
class SpotAuditSpec:
    """Paid same-tier or cross-tier spot audit with discrepancy circuit breaking and repair."""

    mechanisms: tuple[str, ...] = ("closure", "S4", "S1", "S2")
    audit_tier: str | None = None
    sample_size: int = 2
    every_waves: int = 1
    min_pool_size: int = 1
    min_samples: int = 1
    max_mismatch_rate: float = 0.25
    max_mean_prob_diff: float | None = None
    confidence: float = 0.95
    repair_on_trip: bool = True
    repair_scope: Literal["affected", "mechanism"] = "mechanism"
    seed: int = 20261212

    def __post_init__(self):
        if not isinstance(self.mechanisms, tuple):
            object.__setattr__(self, "mechanisms", tuple(self.mechanisms))
        valid_mechs = {"closure", "S4", "S1", "S2", "S0"}
        if not self.mechanisms or any(m not in valid_mechs for m in self.mechanisms):
            raise ValueError(f"invalid spot-audit mechanisms: {self.mechanisms}")
        if (
            self.sample_size < 1
            or self.every_waves < 1
            or self.min_pool_size < 1
            or self.min_samples < 1
        ):
            raise ValueError("spot-audit counts must be >= 1")
        if not 0.0 <= self.max_mismatch_rate <= 1.0 or not 0.0 < self.confidence < 1.0:
            raise ValueError("invalid max_mismatch_rate or confidence")
        if self.max_mean_prob_diff is not None and not 0.0 <= self.max_mean_prob_diff <= 1.0:
            raise ValueError("invalid max_mean_prob_diff")
        if self.repair_scope not in ("affected", "mechanism"):
            raise ValueError(f"unknown repair_scope {self.repair_scope!r}")


@dataclass(frozen=True)
class RuntimeControls:
    """Optional Layer-3 controls passed to runner.run(..., controls=...)."""

    closure: ClosureSpec | None = None
    admissions: tuple[AdmissionSpec, ...] = ()
    spot_audit: SpotAuditSpec | None = None
    default_admission: Literal["inherit", "deny"] = "inherit"
    fallback_tier: str | None = None

    def __post_init__(self):
        if isinstance(self.closure, dict):
            c_dict = {k: v for k, v in self.closure.items() if k != "name"}
            object.__setattr__(self, "closure", ClosureSpec(**c_dict))
        raw_adm = (
            (self.admissions,)
            if isinstance(self.admissions, (AdmissionSpec, dict))
            else self.admissions
        )
        coerced_adm = tuple(
            AdmissionSpec(**{k: v for k, v in item.items() if k != "name"})
            if isinstance(item, dict)
            else item
            for item in raw_adm
        )
        object.__setattr__(self, "admissions", coerced_adm)
        if isinstance(self.spot_audit, dict):
            s_dict = {k: v for k, v in self.spot_audit.items() if k != "name"}
            object.__setattr__(self, "spot_audit", SpotAuditSpec(**s_dict))
        if self.default_admission not in ("inherit", "deny"):
            raise ValueError(f"unknown default_admission {self.default_admission!r}")


@dataclass
class _AdmissionTask:
    key: str
    kind: str  # "closure" | "S4" | "group"
    spec: AdmissionSpec
    group_key: tuple[str, str, int] | None = None
    status: Literal["probing", "admitted", "denied"] = "denied"
    basis: str = ""
    reason: str = ""
    probe_tier: str = ""
    reference_tier: str = ""
    sampled_population: int = 0
    valid_cases: int = 0
    violations: int = 0
    violation_rate: float | None = None
    violation_ucb: float | None = None
    cost_ratio: float | None = None
    fallback_rate: float | None = None
    probe_keys: list[str] = field(default_factory=list)
    # Internal probe plan items
    probe_window: int = 0
    triples: list[tuple[str, str, str]] = field(default_factory=list)
    s4_pairs: list[str] = field(default_factory=list)
    s4_atom_keys: list[str] = field(default_factory=list)
    group_samples: list[ActionSpec] = field(default_factory=list)
    audit_closed_keys: list[str] = field(default_factory=list)


@dataclass
class _MechanismAuditStats:
    mechanism: str
    audited: int = 0
    mismatches: int = 0
    prob_diff_sum: float = 0.0
    tripped: bool = False
    trip_wave: int | None = None
    affected: int = 0
    rolled_back: int = 0
    repaired: int = 0
    unrepaired: int = 0
    audit_keys: list[str] = field(default_factory=list)
    repair_keys: list[str] = field(default_factory=list)
    sampled_cids: list[str] = field(default_factory=list)
    inclusion_probs: list[float] = field(default_factory=list)
    bad_parent_keys: set[str] = field(default_factory=set)


class ControlRuntime:
    """Single-loop runtime state for admission probes, closure, spot audit, and budget repair."""

    def __init__(self, controls: RuntimeControls, state, catalog, contract, estimator, codecs):
        self.controls = controls
        self.state = state
        self.catalog = catalog
        self.contract = contract
        self.estimator = estimator
        self.codecs = codecs

        self.closure_engine: RelationClosureEngine | None = (
            RelationClosureEngine(controls.closure) if controls.closure is not None else None
        )
        if self.closure_engine is not None:
            self.closure_engine.validate_candidates(state.candidates)

        self.original_groups: dict[tuple[str, str, int], list[ActionSpec]] = {
            gk: list(glist) for gk, glist in catalog.groups.items()
        }
        self.tasks: dict[str, _AdmissionTask] = {}
        self.task_order: list[str] = []

        self.trigger_parents: dict[str, tuple[str, ...]] = {}
        self.repair_queue: list[tuple[str, ActionSpec, tuple[str, ...], bool]] = []
        self.repair_queued_keys: set[str] = set()
        self.closure_repair_keys: list[str] = []

        self.audit_stats: dict[str, _MechanismAuditStats] = {}
        self.audited_pairs: set[tuple[str, str]] = set()
        self.fresh_for_audit: dict[str, set[str]] = {}
        self.pending_audit_wave: list[tuple[str, str, float | None, bool, tuple[str, ...]]] = []
        self.last_policy_wave_audited: dict[str, int] = {}
        self.policy_waves_elapsed: int = 0
        self.tripped_s0_tiers: set[str] = set()

        self.wave_purpose: str = ""
        self.wave_log: list[tuple[str, str]] = []
        self.wave_ratio: float | None = None
        self._active_wave_tag: tuple[str, str] | None = None
        self._deferred_s4_keys: list[str] = []

    @property
    def defer_s4_materialization(self) -> bool:
        t = self.tasks.get("S4")
        return t is not None and t.status == "probing"

    @property
    def closure_active(self) -> bool:
        if self.closure_engine is None or self.closure_engine.halted:
            return False
        t = self.tasks.get("closure")
        return t is not None and t.status == "admitted"

    def _default_s0_tier(self, preferred: str | None = None) -> str:
        if preferred:
            return preferred
        if self.controls.fallback_tier:
            return self.controls.fallback_tier
        s0_tiers = sorted({t for t, _ in self.catalog.point})
        if not s0_tiers:
            return ""
        if self.catalog.rates:
            ranked = [t for t in s0_tiers if t in self.catalog.rates]
            if ranked:
                return max(ranked, key=lambda t: self.catalog.rates[t])
        return s0_tiers[0]

    def _find_spec(self, candidates: tuple[str, ...]) -> AdmissionSpec | None:
        by_target = {s.target: s for s in self.controls.admissions}
        for key in candidates:
            if key in by_target:
                return by_target[key]
        return None

    def initialize(self) -> None:
        # 1. Closure admission setup
        if self.closure_engine is not None:
            c_spec = self.closure_engine.spec
            adm = self._find_spec(("closure", c_spec.kind))
            if adm is None:
                cat_basis = self.catalog.admissions.get("closure") or self.catalog.admissions.get(
                    c_spec.kind
                )
                if c_spec.basis:
                    adm = AdmissionSpec("closure", mode="declared", basis=c_spec.basis)
                elif cat_basis:
                    adm = AdmissionSpec("closure", mode="declared", basis=str(cat_basis))
                else:
                    adm = AdmissionSpec("closure", mode="deny")
            allowed = c_spec.allowed_tiers[0] if c_spec.allowed_tiers else None
            p_tier = adm.probe_tier or self._default_s0_tier(allowed)
            r_tier = adm.reference_tier or p_tier
            task = _AdmissionTask(
                key="closure",
                kind="closure",
                spec=adm,
                probe_tier=p_tier,
                reference_tier=r_tier,
            )
            self._init_task(task)

        # 2. S4 admission setup
        has_s4_actions = any(a.kind == "S4" for a in self.catalog.actions.values())
        s4_adm = self._find_spec(("S4",))
        if has_s4_actions or s4_adm is not None or "S4" in self.catalog.admissions:
            if s4_adm is None:
                cat_s4 = self.catalog.admissions.get("S4")
                if cat_s4:
                    s4_adm = AdmissionSpec("S4", mode="declared", basis=str(cat_s4))
                else:
                    s4_adm = AdmissionSpec("S4", mode="deny")
            s4_tiers = sorted({t for t, _ in self.catalog.entities})
            p_tier = s4_adm.probe_tier or (s4_tiers[0] if s4_tiers else self._default_s0_tier())
            r_tier = s4_adm.reference_tier or p_tier
            task = _AdmissionTask(
                key="S4",
                kind="S4",
                spec=s4_adm,
                probe_tier=p_tier,
                reference_tier=r_tier,
            )
            self._init_task(task)

        # 3. Group (S1/S2) admission setup
        for gk in sorted(self.original_groups):
            g_tier, g_kind, g_k = gk
            t_key = f"{g_kind}:{g_tier}:{g_k}"
            g_adm = self._find_spec((t_key, f"{g_kind}:{g_tier}", g_kind, "groups"))
            if g_adm is None:
                cat_g = (
                    self.catalog.admissions.get(t_key)
                    or self.catalog.admissions.get(g_kind)
                    or self.catalog.admissions.get("groups")
                )
                if cat_g:
                    g_adm = AdmissionSpec(t_key, mode="declared", basis=str(cat_g))
                elif self.controls.default_admission == "deny":
                    g_adm = AdmissionSpec(t_key, mode="deny")
                else:
                    continue
            r_tier = g_adm.reference_tier or g_tier
            task = _AdmissionTask(
                key=t_key,
                kind="group",
                spec=g_adm,
                group_key=gk,
                probe_tier=g_tier,
                reference_tier=r_tier,
            )
            self._init_task(task)

        if self.controls.spot_audit is not None:
            for m in self.controls.spot_audit.mechanisms:
                self.audit_stats[m] = _MechanismAuditStats(m)
                self.fresh_for_audit[m] = set()

    def _init_task(self, task: _AdmissionTask) -> None:
        self.tasks[task.key] = task
        self.task_order.append(task.key)
        spec = task.spec
        if spec.mode == "declared":
            cat_existing = self.catalog.admissions.get(task.key)
            basis = spec.basis or (str(cat_existing) if cat_existing else "")
            if basis:
                task.status = "admitted"
                task.basis = basis
                task.reason = "declared"
                self._enable_target(task, basis)
            else:
                task.status = "denied"
                task.reason = "missing declaration basis"
                self._disable_target(task)
            return

        if spec.mode == "deny":
            task.status = "denied"
            task.reason = "default deny"
            self._disable_target(task)
            return

        # mode == "probe": temporarily withhold target until probe passes
        task.status = "probing"
        self._disable_target(task)
        if task.kind == "closure" and self.closure_engine is not None:
            all_triples = self.closure_engine.sample_probe_triples(spec.seed)
            valid_triples = [
                (ab, bc, ac)
                for ab, bc, ac in all_triples
                if (task.probe_tier, ab) in self.catalog.point
                and (task.probe_tier, bc) in self.catalog.point
                and (task.reference_tier, ac) in self.catalog.point
            ]
            task.sampled_population = len(valid_triples)
            cap = max(spec.sample_size * 3, spec.min_valid * 3)
            task.triples = valid_triples[:cap]
            task.probe_window = min(spec.sample_size, len(task.triples))
            if len(task.triples) < spec.min_valid:
                task.status = "denied"
                task.reason = "insufficient probe triples"
        elif task.kind == "S4":
            eligible_cids = [
                cid
                for cid, c in self.state.candidates.items()
                if c.entities
                and all((task.probe_tier, e) in self.catalog.entities for e in c.entities)
                and (task.reference_tier, cid) in self.catalog.point
            ]
            task.sampled_population = len(eligible_cids)
            ranked = sorted(
                eligible_cids,
                key=lambda cid: hashlib.sha256(f"s4_probe|{spec.seed}|{cid}".encode()).digest(),
            )
            task.s4_pairs = ranked[: spec.sample_size]
            if len(task.s4_pairs) < spec.min_valid:
                task.status = "denied"
                task.reason = "insufficient S4 probe pairs"
            else:
                atoms: dict[str, str] = {}
                for cid in task.s4_pairs:
                    for e in self.state.candidates[cid].entities:
                        act = self.catalog.entities[task.probe_tier, e]
                        atoms[act.key] = act.key
                task.s4_atom_keys = list(atoms.keys())
        elif task.kind == "group" and task.group_key is not None:
            pool = self.original_groups.get(task.group_key, [])
            eligible_groups = [
                g
                for g in pool
                if len(g.members) > 1
                and all((task.probe_tier, m) in self.catalog.point for m in g.members)
                and (
                    not spec.audit_closed
                    or all((task.reference_tier, m) in self.catalog.point for m in g.members)
                )
            ]
            task.sampled_population = len(eligible_groups)
            ranked_g = sorted(
                eligible_groups,
                key=lambda g: hashlib.sha256(
                    f"group_probe|{spec.seed}|{g.group_key}".encode()
                ).digest(),
            )
            task.group_samples = ranked_g[: spec.sample_size]
            if not task.group_samples or len(task.group_samples) < spec.min_valid:
                task.status = "denied"
                task.reason = "insufficient probe groups"

    def _enable_target(self, task: _AdmissionTask, basis: str) -> None:
        self.catalog.admissions[task.key] = basis
        if task.kind == "S4":
            self.catalog.admissions["S4"] = basis
        elif task.kind == "closure" and self.closure_engine is not None:
            self.catalog.admissions["closure"] = basis
        elif task.kind == "group" and task.group_key is not None:
            self.catalog.groups[task.group_key] = list(self.original_groups.get(task.group_key, ()))

    def _disable_target(self, task: _AdmissionTask) -> None:
        self.catalog.admissions.pop(task.key, None)
        if task.kind == "S4":
            self.catalog.admissions.pop("S4", None)
        elif task.kind == "closure":
            self.catalog.admissions.pop("closure", None)
        elif task.kind == "group" and task.group_key is not None:
            self.catalog.groups.pop(task.group_key, None)

    def _is_positive_decision(
        self, prob: float | None, eligible: bool = True, source: str = "S0"
    ) -> bool:
        if not eligible or prob is None:
            return False
        if source == "prior" and not self.contract.allow_prior:
            return False
        return self.contract.gain(float(prob)) >= -1e-15

    def _affordable_prefix(self, actions: list[ActionSpec], available: float) -> list[ActionSpec]:
        feas = getattr(self.state, "feasibility", None)
        chosen: list[ActionSpec] = []
        rem = available
        covered: set[str] = set()
        for a in actions:
            if a.key in self.state.requested or a.key in self.catalog.paid:
                continue
            if a.kind in ("S1", "S2") and covered.intersection(a.members):
                continue
            if feas is not None:
                res = feas.check(a, self.state, self.catalog, self.contract, available=rem)
                if not res.feasible:
                    continue
                need = res.immediate_cost + res.commit_cost
            else:
                need = self.catalog.estimate(a)
                if need > rem + 1e-12:
                    continue
            rem -= need
            chosen.append(a)
            if a.kind != "S4":
                covered.update(a.members)
            if len(chosen) >= self.contract.wave_size:
                break
        return chosen

    def _evaluate_closure_antecedent(self, task: _AdmissionTask, ab: str, bc: str) -> int | None:
        assert self.closure_engine is not None
        c_spec = self.closure_engine.spec
        k_ab = self.catalog.point[task.probe_tier, ab].key
        k_bc = self.catalog.point[task.probe_tier, bc].key
        if k_ab not in self.catalog.paid or k_bc not in self.catalog.paid:
            return None
        d_ab = self.state.decisions[ab]
        d_bc = self.state.decisions[bc]
        if d_ab.probability is None or d_bc.probability is None:
            return None
        p1, p2 = float(d_ab.probability), float(d_bc.probability)
        if ab == bc:
            if p1 >= c_spec.pos_threshold:
                return 1 if c_spec.kind == "equivalence" else 0
            if c_spec.kind == "equivalence" and p1 <= c_spec.neg_threshold:
                return 0
            return None
        if p1 >= c_spec.pos_threshold and p2 >= c_spec.pos_threshold:
            return 1
        if c_spec.kind == "equivalence" and (
            (p1 >= c_spec.pos_threshold and p2 <= c_spec.neg_threshold)
            or (p1 <= c_spec.neg_threshold and p2 >= c_spec.pos_threshold)
        ):
            return 0
        return None

    def _finalize_closure_probe(self, task: _AdmissionTask) -> None:
        assert self.closure_engine is not None
        spec = task.spec
        valid = 0
        viol = 0
        for ab, bc, ac in task.triples[: task.probe_window]:
            pred = self._evaluate_closure_antecedent(task, ab, bc)
            if pred is None:
                continue
            k_ac = self.catalog.point[task.reference_tier, ac].key
            if k_ac not in self.catalog.paid:
                continue
            d_ac = self.state.decisions[ac]
            if d_ac.probability is None:
                continue
            valid += 1
            actual_pos = self._is_positive_decision(d_ac.probability, True, "S0")
            if bool(pred) != actual_pos:
                viol += 1
        task.valid_cases = valid
        task.violations = viol
        task.violation_rate = (viol / valid) if valid > 0 else None
        task.violation_ucb = (
            clopper_pearson_ucb(viol, valid, spec.confidence) if valid > 0 else None
        )
        ok = (
            valid >= spec.min_valid
            and (
                task.violation_rate is not None
                and task.violation_rate <= spec.max_violation_rate + 1e-12
            )
            and (
                spec.max_violation_ucb is None
                or (
                    task.violation_ucb is not None
                    and task.violation_ucb <= spec.max_violation_ucb + 1e-12
                )
            )
        )
        self.wave_ratio = task.violation_rate
        if ok:
            basis = (
                f"probe(valid={valid},viol={viol},rate={task.violation_rate:.4f},"
                f"ucb={task.violation_ucb:.4f})"
            )
            task.status = "admitted"
            task.basis = basis
            task.reason = "probe passed"
            self._enable_target(task, basis)
            rolled = self.closure_engine.apply_wave(self.state, self.catalog, self.state.wave)
            if self.closure_engine.halted:
                task.status = "denied"
                task.reason = "conflict detected on probe observations"
                self._disable_target(task)
                if rolled and self.closure_engine.spec.recompute_on_conflict:
                    self._enqueue_closure_repairs(rolled, task.reference_tier)
        else:
            task.status = "denied"
            task.reason = (
                "insufficient valid antecedents"
                if valid < spec.min_valid
                else "violation rate exceeded threshold"
            )
            self._disable_target(task)
        self.wave_log.append(
            (
                "admission:closure",
                json.dumps(
                    {
                        "status": task.status,
                        "valid_cases": task.valid_cases,
                        "violations": task.violations,
                        "violation_rate": task.violation_rate,
                        "violation_ucb": task.violation_ucb,
                        "reason": task.reason,
                    },
                    sort_keys=True,
                ),
            )
        )

    def _finalize_s4_probe(self, task: _AdmissionTask, apply_s4_cb) -> None:
        spec = task.spec
        ties = 0
        valid = 0
        viol = 0
        evaluated = 0
        s4_codec = self.codecs["S4"]
        for cid in task.s4_pairs:
            ents = self.state.candidates[cid].entities
            atom_acts = [self.catalog.entities[task.probe_tier, e] for e in ents]
            ref_act = self.catalog.point[task.reference_tier, cid]
            if (
                not all(a.key in self.catalog.paid for a in atom_acts)
                or ref_act.key not in self.catalog.paid
            ):
                continue
            evaluated += 1
            obs = tuple(self.catalog.paid[a.key] for a in atom_acts)
            p_raw, tie = (None, True) if any(o.invalid for o in obs) else s4_codec.decode(obs)
            ref_obs = self.catalog.paid[ref_act.key]
            if ref_obs.invalid:
                continue
            ref_p = self.estimator.estimate(
                self.codecs["S0"].decode((ref_obs,)), ref_act, self.catalog
            )
            if tie or p_raw is None:
                ties += 1
                continue
            valid += 1
            p_s4 = self.estimator.estimate(p_raw, atom_acts[0], self.catalog)
            if self._is_positive_decision(p_s4) != self._is_positive_decision(ref_p):
                viol += 1

        task.valid_cases = valid
        task.violations = viol
        task.fallback_rate = (ties / evaluated) if evaluated > 0 else None
        task.violation_rate = (
            (viol / valid) if valid > 0 else (0.0 if spec.min_valid == 0 else None)
        )
        task.violation_ucb = (
            clopper_pearson_ucb(viol, valid, spec.confidence) if valid > 0 else None
        )
        ok = (
            evaluated > 0
            and valid >= spec.min_valid
            and (
                task.fallback_rate is not None
                and task.fallback_rate <= spec.max_fallback_rate + 1e-12
            )
            and (
                task.violation_rate is not None
                and task.violation_rate <= spec.max_violation_rate + 1e-12
            )
            and (
                spec.max_violation_ucb is None
                or (
                    task.violation_ucb is not None
                    and task.violation_ucb <= spec.max_violation_ucb + 1e-12
                )
            )
        )
        self.wave_ratio = (
            task.violation_rate if task.violation_rate is not None else task.fallback_rate
        )
        if ok:
            basis = (
                f"probe(valid={valid},viol={viol},tie_rate={task.fallback_rate:.4f},"
                f"ucb={task.violation_ucb})"
            )
            task.status = "admitted"
            task.basis = basis
            task.reason = "probe passed"
            self._enable_target(task, basis)
            for a_key in self._deferred_s4_keys:
                apply_s4_cb(self.catalog.actions[a_key])
            self._deferred_s4_keys.clear()
        else:
            task.status = "denied"
            task.reason = (
                "insufficient non-tie S4 probe cases"
                if valid < spec.min_valid
                else (
                    "S4 fallback rate exceeded threshold"
                    if (task.fallback_rate or 0.0) > spec.max_fallback_rate + 1e-12
                    else "S4 violation rate exceeded threshold"
                )
            )
            self._disable_target(task)
            self._deferred_s4_keys.clear()
        self.wave_log.append(
            (
                "admission:S4",
                json.dumps(
                    {
                        "status": task.status,
                        "valid_cases": task.valid_cases,
                        "violations": task.violations,
                        "violation_rate": task.violation_rate,
                        "fallback_rate": task.fallback_rate,
                        "reason": task.reason,
                    },
                    sort_keys=True,
                ),
            )
        )

    def _finalize_group_probe(self, task: _AdmissionTask, ledger) -> None:
        spec = task.spec
        paid_groups = [g for g in task.group_samples if g.key in self.catalog.paid]
        base_cost = fsum(
            _full_action_cost(self.catalog.point[task.probe_tier, m], self.catalog)
            for g in paid_groups
            for m in g.members
        )
        exec_cost = fsum(ledger.charges.get(g.key, g.cost) for g in paid_groups)
        for g in paid_groups:
            for fk in self.state.fallbacks.get(g.key, ()):
                if fk in ledger.charges:
                    exec_cost += ledger.charges[fk]
                else:
                    exec_cost += _full_action_cost(self.catalog.actions[fk], self.catalog)
        cost_ratio = (exec_cost / base_cost) if base_cost > 0 else 1.0
        task.cost_ratio = cost_ratio
        task.fallback_rate = sum(
            len(self.state.fallbacks.get(g.key, ())) for g in paid_groups
        ) / max(1, sum(len(g.members) for g in paid_groups))

        # Trials are groups, even if multiple positives were missed in one group.
        tested = {
            self.catalog.actions[k].members[0]
            for k in task.audit_closed_keys
            if k in self.catalog.paid
        }
        valid = viol = 0
        for g in paid_groups:
            checked = [self.state.decisions[cid] for cid in g.members if cid in tested]
            if self.catalog.paid[g.key].invalid or any(d.probability is None for d in checked):
                continue
            valid += 1
            viol += int(
                any(
                    self._is_positive_decision(d.probability, d.eligible, d.source) for d in checked
                )
            )

        task.valid_cases = valid
        task.violations = viol
        task.violation_rate = (viol / valid) if valid > 0 else None
        task.violation_ucb = (
            clopper_pearson_ucb(viol, valid, spec.confidence) if valid > 0 else None
        )
        ok = (
            valid >= spec.min_valid
            and cost_ratio <= spec.max_cost_ratio + 1e-12
            and task.fallback_rate <= spec.max_fallback_rate + 1e-12
            and (
                task.violation_rate is not None
                and task.violation_rate <= spec.max_violation_rate + 1e-12
            )
            and (
                spec.max_violation_ucb is None
                or (
                    task.violation_ucb is not None
                    and task.violation_ucb <= spec.max_violation_ucb + 1e-12
                )
            )
        )
        self.wave_ratio = cost_ratio
        if ok:
            basis = f"probe(groups={valid},cost_ratio={cost_ratio:.4f},viol={viol})"
            task.status = "admitted"
            task.basis = basis
            task.reason = "probe passed"
            self._enable_target(task, basis)
        else:
            task.status = "denied"
            task.reason = (
                "insufficient probed groups"
                if valid < spec.min_valid
                else (
                    "group cost ratio exceeded threshold"
                    if cost_ratio > spec.max_cost_ratio + 1e-12
                    else "group fallback rate exceeded threshold"
                    if task.fallback_rate > spec.max_fallback_rate + 1e-12
                    else "group false-close violation rate exceeded threshold"
                )
            )
            self._disable_target(task)
            if viol > 0:
                for g in paid_groups:
                    for m in g.members:
                        dec = self.state.decisions[m]
                        if dec.source.endswith(":closed"):
                            self.state.update(
                                Decision(
                                    m,
                                    self.state.candidates[m].prior,
                                    "prior",
                                    (),
                                    True,
                                    dec.dependencies,
                                )
                            )
        self.wave_log.append(
            (
                f"admission:{task.key}",
                json.dumps(
                    {
                        "status": task.status,
                        "valid_cases": task.valid_cases,
                        "violations": task.violations,
                        "cost_ratio": task.cost_ratio,
                        "reason": task.reason,
                    },
                    sort_keys=True,
                ),
            )
        )

    def refresh_before_wave(self, ledger, apply_s4_cb) -> None:
        """Advance multi-wave group/closure/S4 probes once pending followups finish."""
        self.wave_purpose = ""
        self.wave_log.clear()
        self.wave_ratio = None
        self._active_wave_tag = None

        for t_key in self.task_order:
            task = self.tasks[t_key]
            if task.status != "probing":
                continue
            if task.kind == "group":
                # Wait until any pending followups from already-dispatched probe groups finish
                group_followup_keys = {
                    fk for g in task.group_samples for fk in self.state.fallbacks.get(g.key, ())
                }
                if group_followup_keys.intersection(self.state.pending):
                    return
                all_groups_paid = all(g.key in self.catalog.paid for g in task.group_samples)
                if all_groups_paid:
                    if task.spec.audit_closed and not task.audit_closed_keys:
                        for g in task.group_samples:
                            for m in g.members:
                                dec = self.state.decisions[m]
                                if dec.source.endswith(":closed"):
                                    act = self.catalog.point[task.reference_tier, m]
                                    if (
                                        act.key not in self.catalog.paid
                                        and act.key not in task.audit_closed_keys
                                    ):
                                        task.audit_closed_keys.append(act.key)
                                        self.trigger_parents[act.key] = dec.dependencies
                    pending_closed = [
                        k for k in task.audit_closed_keys if k not in self.catalog.paid
                    ]
                    if not pending_closed:
                        self._finalize_group_probe(task, ledger)

    def _enqueue_closure_repairs(self, cids: tuple[str, ...], fallback_tier: str) -> None:
        tier = (
            self.closure_engine.spec.repair_tier
            if (self.closure_engine and self.closure_engine.spec.repair_tier)
            else self._default_s0_tier(fallback_tier)
        )
        for cid in cids:
            if (tier, cid) not in self.catalog.point:
                continue
            act = self.catalog.point[tier, cid]
            if act.key in self.catalog.paid or act.key in self.repair_queued_keys:
                continue
            trig = tuple(k for k in self.state.decisions[cid].triggered_by if k != act.key)
            self.trigger_parents[act.key] = trig
            self.repair_queue.append(("closure", act, trig, True))
            self.repair_queued_keys.add(act.key)

    def _infer_decision_mechanism_and_tier(self, dec: Decision) -> tuple[str | None, str]:
        src = dec.source
        dep_tier = ""
        if dec.dependencies:
            dep_act = self.catalog.actions.get(dec.dependencies[0])
            if dep_act is not None:
                dep_tier = dep_act.tier
        if src.startswith("closure:"):
            return "closure", dep_tier or self._default_s0_tier()
        if src == "S4":
            return "S4", dep_tier or self._default_s0_tier()
        if src == "S1:closed":
            return "S1", dep_tier or self._default_s0_tier()
        if src == "S2:closed":
            return "S2", dep_tier or self._default_s0_tier()
        if src == "S0":
            return "S0", dep_tier or self._default_s0_tier()
        return None, ""

    def _propose_repair_wave(self, ledger) -> Proposal | None:
        if not self.repair_queue:
            return None
        # Drop any repair actions already paid elsewhere
        self.repair_queue = [
            item
            for item in self.repair_queue
            if item[1].key not in self.catalog.paid and item[1].key not in self.state.requested
        ]
        if not self.repair_queue:
            return None
        ordered = sorted(
            self.repair_queue,
            key=lambda item: (
                0 if item[3] else 1,
                -_pending_risk(item[1], self.state, self.contract)
                / max(self.catalog.estimate(item[1]), 1e-12),
                self.catalog.estimate(item[1]),
                item[1].members[0],
            ),
        )
        affordable = self._affordable_prefix([item[1] for item in ordered], ledger.available)
        if not affordable:
            for mech, act, _, _ in self.repair_queue:
                self.state.unverified.setdefault(act.members[0], "insufficient balance")
                if mech in self.audit_stats:
                    self.audit_stats[mech].unrepaired += 1
            self.repair_queue.clear()
            return None
        aff_keys = {a.key for a in affordable}
        chosen_mechs = []
        remaining_q = []
        for item in self.repair_queue:
            if item[1].key in aff_keys:
                chosen_mechs.append(item[0])
                if item[0] == "closure":
                    self.closure_repair_keys.append(item[1].key)
                if item[0] in self.audit_stats:
                    self.audit_stats[item[0]].repair_keys.append(item[1].key)
            else:
                remaining_q.append(item)
        self.repair_queue = remaining_q
        mech_tag = chosen_mechs[0]
        self.wave_purpose = "repair"
        self._active_wave_tag = ("repair", mech_tag)
        return Proposal(tuple(affordable), f"circuit repair:{mech_tag}")

    def _propose_spot_audit_wave(self, ledger) -> Proposal | None:
        spec = self.controls.spot_audit
        if spec is None:
            return None
        for mech in spec.mechanisms:
            m_stats = self.audit_stats[mech]
            if m_stats.tripped or not self.fresh_for_audit.get(mech):
                continue
            last_pw = self.last_policy_wave_audited.get(mech)
            if last_pw is not None and self.policy_waves_elapsed - last_pw < spec.every_waves:
                continue
            pool: list[tuple[str, ActionSpec, str, float | None, bool, tuple[str, ...]]] = []
            for cid in sorted(self.state.candidates):
                if (mech, cid) in self.audited_pairs:
                    continue
                dec = self.state.decisions[cid]
                d_mech, d_tier = self._infer_decision_mechanism_and_tier(dec)
                if d_mech != mech:
                    continue
                eff_tier = spec.audit_tier or d_tier
                if mech == "S0" and (spec.audit_tier is None or d_tier == eff_tier):
                    continue
                if (eff_tier, cid) not in self.catalog.point:
                    continue
                act = self.catalog.point[eff_tier, cid]
                if act.key in self.catalog.paid or act.key in self.state.requested:
                    continue
                was_pos = self._is_positive_decision(dec.probability, dec.eligible, dec.source)
                pool.append((cid, act, mech, dec.probability, was_pos, dec.dependencies))
            if len(pool) < spec.min_pool_size:
                continue
            ranked = sorted(
                pool,
                key=lambda item: hashlib.sha256(
                    f"spot_audit|{spec.seed}|{self.state.wave}|{mech}|{item[0]}".encode()
                ).digest(),
            )
            target_n = min(spec.sample_size, self.contract.wave_size, len(ranked))
            # Determine n before looking at the random order. Filtering a sampled
            # expensive item after the draw would invalidate the reported n/N.
            worst = sorted((self.catalog.estimate(x[1]) for x in pool), reverse=True)
            while target_n and fsum(worst[:target_n]) > ledger.available + 1e-12:
                target_n -= 1
            cand_acts = [item[1] for item in ranked[:target_n]]
            affordable = self._affordable_prefix(cand_acts, ledger.available)
            if not affordable or len(affordable) != target_n:
                continue
            aff_keys = {a.key for a in affordable}
            inc_prob = len(affordable) / len(pool)
            self.pending_audit_wave = []
            for cid, act, m_name, prev_p, prev_pos, prev_deps in ranked[:target_n]:
                if act.key in aff_keys:
                    self.audited_pairs.add((m_name, cid))
                    trig = tuple(k for k in prev_deps if k != act.key)
                    self.trigger_parents[act.key] = trig
                    self.pending_audit_wave.append((cid, m_name, prev_p, prev_pos, prev_deps))
                    m_stats.audit_keys.append(act.key)
                    m_stats.sampled_cids.append(cid)
                    m_stats.inclusion_probs.append(inc_prob)
            for a in affordable:
                self.fresh_for_audit[mech].discard(a.members[0])
            self.last_policy_wave_audited[mech] = self.policy_waves_elapsed
            self.wave_purpose = "audit"
            self._active_wave_tag = ("audit", mech)
            return Proposal(tuple(affordable), f"spot audit:{mech}")
        return None

    def _propose_admission_probe_wave(self, ledger, apply_s4_cb) -> Proposal | None:
        for t_key in self.task_order:
            task = self.tasks[t_key]
            if task.status != "probing":
                continue
            needed: list[ActionSpec] = []
            if task.kind == "closure":
                # Stage 1: antecedents (ab, bc) for up to probe_window triples (expand if < min_valid)
                seen_k: set[str] = set()
                active_triples = task.triples[: task.probe_window]
                ant_done = True
                for ab, bc, _ac in active_triples:
                    for cid in (ab, bc):
                        act = self.catalog.point[task.probe_tier, cid]
                        if act.key not in self.catalog.paid and act.key not in seen_k:
                            needed.append(act)
                            seen_k.add(act.key)
                            ant_done = False
                if ant_done:
                    # Stage 2: conclusion ac for valid antecedents; expand probe_window if < min_valid
                    valid_so_far = 0
                    for ab, bc, ac in active_triples:
                        if self._evaluate_closure_antecedent(task, ab, bc) is not None:
                            valid_so_far += 1
                            act_ac = self.catalog.point[task.reference_tier, ac]
                            if act_ac.key not in self.catalog.paid and act_ac.key not in seen_k:
                                needed.append(act_ac)
                                seen_k.add(act_ac.key)
                    while (
                        not needed
                        and valid_so_far < task.spec.min_valid
                        and task.probe_window < len(task.triples)
                    ):
                        ab, bc, ac = task.triples[task.probe_window]
                        task.probe_window += 1
                        for cid in (ab, bc):
                            act = self.catalog.point[task.probe_tier, cid]
                            if act.key not in self.catalog.paid and act.key not in seen_k:
                                needed.append(act)
                                seen_k.add(act.key)
                        if (
                            not needed
                            and self._evaluate_closure_antecedent(task, ab, bc) is not None
                        ):
                            valid_so_far += 1
                            act_ac = self.catalog.point[task.reference_tier, ac]
                            if act_ac.key not in self.catalog.paid and act_ac.key not in seen_k:
                                needed.append(act_ac)
                                seen_k.add(act_ac.key)
                    if not needed:
                        self._finalize_closure_probe(task)
                        continue
            elif task.kind == "S4":
                for ak in task.s4_atom_keys:
                    if ak not in self.catalog.paid:
                        needed.append(self.catalog.actions[ak])
                for cid in task.s4_pairs:
                    ref_act = self.catalog.point[task.reference_tier, cid]
                    if ref_act.key not in self.catalog.paid:
                        needed.append(ref_act)
                if not needed:
                    self._finalize_s4_probe(task, apply_s4_cb)
                    continue
            elif task.kind == "group":
                for g in task.group_samples:
                    if g.key not in self.catalog.paid and g.key not in self.state.requested:
                        needed.append(g)
                if not needed:
                    for ak in task.audit_closed_keys:
                        if ak not in self.catalog.paid:
                            needed.append(self.catalog.actions[ak])
                if not needed:
                    self._finalize_group_probe(task, ledger)
                    continue

            if task.kind == "S4":
                # Temporarily allow S4 actions through ActionFeasibility during the S4 admission probe
                self.catalog.admissions["S4"] = "probing"
            affordable = self._affordable_prefix(needed, ledger.available)
            if task.kind == "S4" and not affordable:
                self.catalog.admissions.pop("S4", None)
            if not affordable:
                task.status = "denied"
                task.reason = "insufficient budget for admission probe"
                self._disable_target(task)
                self.wave_log.append(
                    (
                        f"admission:{task.key}",
                        json.dumps({"status": "denied", "reason": task.reason}, sort_keys=True),
                    )
                )
                continue
            for a in affordable:
                task.probe_keys.append(a.key)
            self.wave_purpose = "probe"
            self._active_wave_tag = ("probe", task.key)
            return Proposal(tuple(affordable), f"admission probe:{task.key}")
        return None

    def propose_control_wave(self, ledger, apply_s4_cb) -> Proposal | None:
        rep = self._propose_repair_wave(ledger)
        if rep is not None:
            return rep
        aud = self._propose_spot_audit_wave(ledger)
        if aud is not None:
            return aud
        return self._propose_admission_probe_wave(ledger, apply_s4_cb)

    def propose_policy_wave(self, policy) -> Proposal:
        # Automatic S0 fallback when controls denied or circuit-broke a static structure policy
        if isinstance(policy, StaticScore) and not self.catalog.admissions.get("S4"):
            t = self.tasks.get("S4")
            m = self.audit_stats.get("S4")
            if (t is not None and t.spec.fallback_to_s0) or (m is not None and m.tripped):
                fb = StaticS0(self._default_s0_tier(policy.tier)).propose_wave(
                    self.state, self.catalog, self.contract
                )
                return self._filter_closure_resolved(
                    Proposal(fb.actions, "fallback S0" if fb.actions else "complete", fb.estimate)
                )
        if isinstance(policy, StaticGroups):
            gk = (policy.tier, policy.structure, policy.k)
            if not self.catalog.groups.get(gk):
                t_key = f"{policy.structure}:{policy.tier}:{policy.k}"
                t = self.tasks.get(t_key)
                m = self.audit_stats.get(policy.structure)
                if (t is not None and t.spec.fallback_to_s0) or (m is not None and m.tripped):
                    fb = StaticS0(self._default_s0_tier(policy.tier)).propose_wave(
                        self.state, self.catalog, self.contract
                    )
                    return self._filter_closure_resolved(
                        Proposal(
                            fb.actions, "fallback S0" if fb.actions else "complete", fb.estimate
                        )
                    )
        if isinstance(policy, StaticS0) and policy.tier in self.tripped_s0_tiers:
            up_tier = (
                self.controls.spot_audit.audit_tier
                if (self.controls.spot_audit and self.controls.spot_audit.audit_tier)
                else self._default_s0_tier()
            )
            if up_tier and up_tier != policy.tier:
                self.wave_purpose = "upgrade"
                up = StaticS0(up_tier).propose_wave(self.state, self.catalog, self.contract)
                return self._filter_closure_resolved(
                    Proposal(up.actions, f"upgraded S0:{up_tier}" if up.actions else "complete")
                )

        if isinstance(policy, StaticS0) and self.closure_active:
            unresolved_acts = [
                self.catalog.point[policy.tier, cid]
                for part in self.state.partitions.values()
                for cid in part
                if self.state.decisions[cid].source == "prior"
                and (policy.tier, cid) in self.catalog.point
                and self.catalog.point[policy.tier, cid].key not in self.state.requested
            ][: self.contract.wave_size]
            return Proposal(
                tuple(unresolved_acts),
                "static S0" if unresolved_acts else "complete",
            )

        prop = policy.propose_wave(self.state, self.catalog, self.contract)
        return self._filter_closure_resolved(prop)

    def _filter_closure_resolved(self, prop: Proposal) -> Proposal:
        if not prop.actions or not self.closure_active:
            return prop
        filtered = tuple(
            a
            for a in prop.actions
            if not (
                a.kind == "S0" and self.state.decisions[a.members[0]].source.startswith("closure:")
            )
        )
        if not filtered:
            return Proposal((), "complete", prop.estimate)
        return Proposal(filtered, prop.reason, prop.estimate)

    def note_deferred_s4(self, action_key: str) -> None:
        if action_key not in self._deferred_s4_keys:
            self._deferred_s4_keys.append(action_key)

    def _trip_mechanism(self, mech: str, trigger_keys: tuple[str, ...]) -> None:
        spec = self.controls.spot_audit
        assert spec is not None
        m_stats = self.audit_stats[mech]
        m_stats.tripped = True
        m_stats.trip_wave = self.state.wave

        # 1. Disable broken mechanism
        if mech == "closure":
            self.catalog.admissions.pop("closure", None)
            t = self.tasks.get("closure")
            if t is not None:
                t.status = "denied"
                t.reason = "spot-audit circuit break"
        elif mech == "S4":
            self.catalog.admissions.pop("S4", None)
            t = self.tasks.get("S4")
            if t is not None:
                t.status = "denied"
                t.reason = "spot-audit circuit break"
        elif mech in ("S1", "S2"):
            for gk in list(self.catalog.groups):
                if gk[1] == mech:
                    self.catalog.groups.pop(gk, None)
                    task = self.tasks.get(f"{gk[1]}:{gk[0]}:{gk[2]}")
                    if task:
                        task.status = "denied"
                        task.reason = "spot-audit circuit break"
        elif mech == "S0":
            for pk in m_stats.bad_parent_keys:
                act_p = self.catalog.actions.get(pk)
                if act_p is not None and act_p.kind == "S0":
                    self.tripped_s0_tiers.add(act_p.tier)

        # 2. Trace historically affected items via dependency graph & mechanism source
        dep_coupled: set[str] = set()
        for pk in m_stats.bad_parent_keys:
            dep_coupled.update(self.state.affected(pk))

        affected_items: list[tuple[str, str, tuple[str, ...], bool]] = []
        for cid in sorted(self.state.candidates):
            dec = self.state.decisions[cid]
            d_mech, d_tier = self._infer_decision_mechanism_and_tier(dec)
            if d_mech != mech:
                continue
            if mech == "S0" and d_tier not in self.tripped_s0_tiers:
                continue
            is_coupled = cid in dep_coupled or bool(
                m_stats.bad_parent_keys.intersection(dec.dependencies)
            )
            if spec.repair_scope == "affected" and not is_coupled:
                continue
            affected_items.append((cid, d_tier, dec.dependencies, is_coupled))

        m_stats.affected += len(affected_items)
        for cid, d_tier, old_deps, is_coupled in affected_items:
            eff_repair_tier = spec.audit_tier or d_tier
            if mech != "S0":
                trig = tuple(sorted(set(old_deps) | set(trigger_keys)))
                self.state.update(
                    Decision(cid, self.state.candidates[cid].prior, "prior", (), True, trig)
                )
                m_stats.rolled_back += 1
            if spec.repair_on_trip and (eff_repair_tier, cid) in self.catalog.point:
                rep_act = self.catalog.point[eff_repair_tier, cid]
                if (
                    rep_act.key not in self.catalog.paid
                    and rep_act.key not in self.repair_queued_keys
                ):
                    trig_rep = tuple(sorted((set(old_deps) | set(trigger_keys)) - {rep_act.key}))
                    self.trigger_parents[rep_act.key] = trig_rep
                    self.repair_queue.append((mech, rep_act, trig_rep, is_coupled))
                    self.repair_queued_keys.add(rep_act.key)

        if mech == "closure" and self.closure_engine is not None:
            self.closure_engine.halted = True

    def on_wave_settled(
        self, proposal: Proposal, actions: tuple[ActionSpec, ...], ledger, apply_s4_cb
    ) -> None:
        tag = self._active_wave_tag
        if tag is not None and tag[0] == "probe" and tag[1] == "S4":
            # Ensure S4 stays withheld until probe passes
            self.catalog.admissions.pop("S4", None)

        # 1. Process repair wave outcomes
        if tag is not None and tag[0] == "repair":
            mech = tag[1]
            if mech in self.audit_stats:
                self.audit_stats[mech].repaired += len(actions)
            self.wave_log.append(
                (
                    f"repair:{mech}",
                    json.dumps(
                        {"repaired": [a.members[0] for a in actions], "count": len(actions)},
                        sort_keys=True,
                    ),
                )
            )

        # 2. Process spot-audit wave outcomes and evaluate discrepancy circuit breaker
        if tag is not None and tag[0] == "audit" and self.controls.spot_audit is not None:
            mech = tag[1]
            spec = self.controls.spot_audit
            m_stats = self.audit_stats[mech]
            dispatched_cids = {a.members[0]: a.key for a in actions}
            wave_triggers: list[str] = []
            for cid, _m, prev_p, prev_pos, prev_deps in self.pending_audit_wave:
                if cid not in dispatched_cids:
                    continue
                new_dec = self.state.decisions[cid]
                if new_dec.source == "invalid" or new_dec.probability is None:
                    continue
                m_stats.audited += 1
                new_pos = self._is_positive_decision(new_dec.probability, True, "S0")
                p_prev = 0.0 if prev_p is None else float(prev_p)
                m_stats.prob_diff_sum += abs(p_prev - float(new_dec.probability))
                if prev_pos != new_pos:
                    m_stats.mismatches += 1
                    m_stats.bad_parent_keys.update(prev_deps)
                    wave_triggers.append(dispatched_cids[cid])
            self.pending_audit_wave = []

            if m_stats.audited > 0:
                m_rate = m_stats.mismatches / m_stats.audited
                mean_diff = m_stats.prob_diff_sum / m_stats.audited
                self.wave_ratio = m_rate
                should_trip = m_stats.audited >= spec.min_samples and (
                    m_rate > spec.max_mismatch_rate + 1e-12
                    or (
                        spec.max_mean_prob_diff is not None
                        and mean_diff > spec.max_mean_prob_diff + 1e-12
                    )
                )
                if should_trip:
                    self._trip_mechanism(mech, tuple(wave_triggers))
                self.wave_log.append(
                    (
                        f"spot_audit:{mech}",
                        json.dumps(
                            {
                                "audited": m_stats.audited,
                                "mismatches": m_stats.mismatches,
                                "mismatch_rate": m_rate,
                                "mean_prob_diff": mean_diff,
                                "tripped": m_stats.tripped,
                                "rolled_back": m_stats.rolled_back,
                            },
                            sort_keys=True,
                        ),
                    )
                )

        # 3. Check if an active admission probe completed in this wave
        if tag is not None and tag[0] == "probe":
            task = self.tasks[tag[1]]
            if task.status == "probing":
                if task.kind == "S4":
                    atoms_ok = all(ak in self.catalog.paid for ak in task.s4_atom_keys)
                    refs_ok = all(
                        self.catalog.point[task.reference_tier, cid].key in self.catalog.paid
                        for cid in task.s4_pairs
                    )
                    if atoms_ok and refs_ok:
                        self._finalize_s4_probe(task, apply_s4_cb)
                elif task.kind == "closure":
                    active_t = task.triples[: task.probe_window]
                    ant_ok = all(
                        self.catalog.point[task.probe_tier, ab].key in self.catalog.paid
                        and self.catalog.point[task.probe_tier, bc].key in self.catalog.paid
                        for ab, bc, _ in active_t
                    )
                    if ant_ok:
                        concl_needed = [
                            self.catalog.point[task.reference_tier, ac].key
                            for ab, bc, ac in active_t
                            if self._evaluate_closure_antecedent(task, ab, bc) is not None
                        ]
                        if (
                            concl_needed
                            and all(k in self.catalog.paid for k in concl_needed)
                            and (
                                len(concl_needed) >= task.spec.min_valid
                                or len(active_t) == len(task.triples)
                            )
                        ):
                            self._finalize_closure_probe(task)
                elif task.kind == "group":
                    groups_ok = all(g.key in self.catalog.paid for g in task.group_samples)
                    group_followups = {
                        fk for g in task.group_samples for fk in self.state.fallbacks.get(g.key, ())
                    }
                    if (
                        groups_ok
                        and not group_followups.intersection(self.state.pending)
                        and (
                            not task.spec.audit_closed
                            or task.audit_closed_keys
                            and all(k in self.catalog.paid for k in task.audit_closed_keys)
                        )
                    ):
                        self._finalize_group_probe(task, ledger)

        # 4. Run active relation closure on newly paid direct high-confidence S0 edges
        if self.closure_active and self.closure_engine is not None:
            before_pos = self.closure_engine.inferred_pos_count
            before_neg = self.closure_engine.inferred_neg_count
            rolled = self.closure_engine.apply_wave(self.state, self.catalog, self.state.wave)
            delta_pos = self.closure_engine.inferred_pos_count - before_pos
            delta_neg = self.closure_engine.inferred_neg_count - before_neg
            if rolled or self.closure_engine.halted:
                s0_tiers = [a.tier for a in actions if a.kind == "S0"]
                fb_tier = s0_tiers[0] if s0_tiers else self._default_s0_tier()
                if rolled and self.closure_engine.spec.recompute_on_conflict:
                    self._enqueue_closure_repairs(rolled, fb_tier)
                self.wave_log.append(
                    (
                        "closure:conflict",
                        json.dumps(
                            {
                                "halted": self.closure_engine.halted,
                                "rolled_back": list(rolled),
                            },
                            sort_keys=True,
                        ),
                    )
                )
            elif delta_pos or delta_neg:
                self.wave_log.append(
                    (
                        "closure:infer",
                        json.dumps(
                            {"inferred_pos": delta_pos, "inferred_neg": delta_neg},
                            sort_keys=True,
                        ),
                    )
                )

        # 5. Track newly emitted watched mechanism decisions for future spot-audit scheduling
        if tag is None:
            self.policy_waves_elapsed += 1
        if self.controls.spot_audit is not None and (tag is None or tag[0] == "probe"):
            for cid, u_dec in self.state.updates.items():
                d_mech, d_tier = self._infer_decision_mechanism_and_tier(u_dec)
                if d_mech in self.fresh_for_audit and not self.audit_stats[d_mech].tripped:
                    if d_mech == "S0" and (
                        self.controls.spot_audit.audit_tier is None
                        or d_tier == self.controls.spot_audit.audit_tier
                    ):
                        continue
                    if (d_mech, cid) not in self.audited_pairs:
                        self.fresh_for_audit[d_mech].add(cid)

    def summary(self, ledger) -> dict[str, Any]:
        adm_out: dict[str, Any] = {}
        for t_key in self.task_order:
            t = self.tasks[t_key]
            p_cost = fsum(ledger.charges.get(k, 0.0) for k in dict.fromkeys(t.probe_keys))
            adm_out[t_key] = {
                "mode": t.spec.mode,
                "admitted": t.status == "admitted",
                "initially_admitted": t.status == "admitted"
                or t.reason == "spot-audit circuit break",
                "status": t.status,
                "basis": t.basis,
                "reason": t.reason,
                "probe_tier": t.probe_tier,
                "reference_tier": t.reference_tier,
                "sampled_population": t.sampled_population,
                "valid_cases": t.valid_cases,
                "violations": t.violations,
                "violation_rate": t.violation_rate,
                "violation_ucb": t.violation_ucb,
                "cost_ratio": t.cost_ratio,
                "fallback_rate": t.fallback_rate,
                "probe_calls": len(dict.fromkeys(t.probe_keys)),
                "probe_cost": p_cost,
            }

        closure_out = None
        if self.closure_engine is not None:
            t_c = self.tasks.get("closure")
            c_admitted = t_c is not None and t_c.status == "admitted"
            closure_out = self.closure_engine.summary(admitted=c_admitted)
            c_rep_keys = list(dict.fromkeys(self.closure_repair_keys))
            closure_out["repaired"] = sum(1 for k in c_rep_keys if k in ledger.charges)
            closure_out["repair_cost"] = fsum(ledger.charges.get(k, 0.0) for k in c_rep_keys)

        audit_out: dict[str, Any] = {}
        if self.controls.spot_audit is not None:
            conf = self.controls.spot_audit.confidence
            for mech, ms in self.audit_stats.items():
                a_keys = list(dict.fromkeys(ms.audit_keys))
                r_keys = list(dict.fromkeys(ms.repair_keys))
                m_rate = (ms.mismatches / ms.audited) if ms.audited > 0 else None
                m_ucb = (
                    clopper_pearson_ucb(ms.mismatches, ms.audited, conf) if ms.audited > 0 else None
                )
                mean_diff = (ms.prob_diff_sum / ms.audited) if ms.audited > 0 else None
                audit_out[mech] = {
                    "audited": ms.audited,
                    "mismatches": ms.mismatches,
                    "mismatch_rate": m_rate,
                    "mismatch_ucb": m_ucb,
                    "mean_prob_diff": mean_diff,
                    "tripped": ms.tripped,
                    "trip_wave": ms.trip_wave,
                    "affected": ms.affected,
                    "rolled_back": ms.rolled_back,
                    "repaired": ms.repaired,
                    "unrepaired": ms.unrepaired,
                    "audit_calls": len(a_keys),
                    "audit_cost": fsum(ledger.charges.get(k, 0.0) for k in a_keys),
                    "repair_calls": len(r_keys),
                    "repair_cost": fsum(ledger.charges.get(k, 0.0) for k in r_keys),
                    "sampled_cids": list(ms.sampled_cids),
                    "inclusion_probabilities": list(ms.inclusion_probs),
                }

        return {
            "admissions": adm_out,
            "closure": closure_out,
            "spot_audit": audit_out,
        }


def extract_control_report(outcome_or_doc: RunOutcome | dict[str, Any]) -> dict[str, Any]:
    """Parse structured control statistics recorded in RunOutcome.components['control_stats']."""
    comps = (
        dict(outcome_or_doc.components)
        if isinstance(outcome_or_doc, RunOutcome)
        else dict(outcome_or_doc.get("components") or ())
    )
    raw = comps.get("control_stats")
    if not raw:
        return {"admissions": {}, "closure": None, "spot_audit": {}}
    return json.loads(raw) if isinstance(raw, str) else raw
