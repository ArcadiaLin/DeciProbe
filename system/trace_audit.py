"""Policy-independent trace invariant verifier (§4.1).

Reconstructs four-term ledger reservations & carryovers, prediction-vs-actual cost
settlement, evidence monotonicity, S2 pointwise confirmation, S4 distinct-entity
materialization, exact Top-K admission (including deterministic tie-breaking),
final-vs-wave decision consistency, and stopping/pending accountability solely
from the query contract, public action catalog, wave trace, and paid observations.
"""

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import fsum, inf, isclose, isfinite
from pathlib import Path
from typing import Any

from .contracts import (
    QueryContract,
    ReplayBundle,
    ReservationMode,
    RunOutcome,
    group_required_paid_features,
)

REQUIRED_OUTCOME_FIELDS = (
    "contract",
    "returned",
    "decisions",
    "traces",
    "cost",
    "stop_reason",
    "predicted_feasible",
    "pending",
)
REQUIRED_WAVE_FIELDS = (
    "wave",
    "reason",
    "proposed",
    "dispatched",
    "observations",
    "updates",
    "returned",
    "reserved",
    "settled",
    "rejected",
    "pending",
)
REQUIRED_BALANCE_FIELDS = ("settled", "inflight", "committed", "new")
REQUIRED_DECISION_FIELDS = ("candidate_id", "probability", "source", "dependencies", "eligible")
VALID_RESERVATION_MODES = ("lock_min_followup", "cover_max_branch", "best_effort")


@dataclass(frozen=True)
class TraceAuditReport:
    waves: int
    dispatched_calls: int
    distinct_s4_entities: int
    predicted_reserved_total: float
    actual_settled_total: float
    overspend: float
    unjudged_count: int
    pending_count: int
    unfulfilled_count: int
    stop_reason: str
    auxiliary_charges_count: int = 0


def _load_doc(trace_or_outcome: RunOutcome | dict[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(trace_or_outcome, RunOutcome):
        doc = asdict(trace_or_outcome)
        if doc["contract"]["budget"] == float("inf"):
            doc["contract"]["budget"] = None
        return json.loads(json.dumps(doc))
    if isinstance(trace_or_outcome, (str, Path)):
        return json.loads(Path(trace_or_outcome).read_text(encoding="utf-8"))
    if isinstance(trace_or_outcome, dict):
        return trace_or_outcome
    raise TypeError("expected RunOutcome, dict, or JSON path")


def _require_fields(mapping: dict[str, Any], required: tuple[str, ...], context: str) -> None:
    if not isinstance(mapping, dict):
        raise TypeError(f"expected mapping in {context}")
    missing = [k for k in required if k not in mapping]
    if missing:
        raise ValueError(f"trace missing required fields in {context}: {missing}")


def _parse_component_scalar(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _resolve_audit_settings(
    doc: dict[str, Any],
    reservation_mode: ReservationMode | None,
    enforce_default_admission: bool | None,
) -> tuple[str, float, bool]:
    comps = dict(doc.get("components") or ())
    comp_mode = None
    if "reservation_mode" in comps:
        comp_mode = _parse_component_scalar(comps["reservation_mode"])
        if comp_mode not in VALID_RESERVATION_MODES:
            raise ValueError(f"invalid reservation_mode in trace components: {comp_mode!r}")
    if reservation_mode is not None:
        if reservation_mode not in VALID_RESERVATION_MODES:
            raise ValueError(f"unknown reservation_mode {reservation_mode!r}")
        if comp_mode is not None and reservation_mode != comp_mode:
            raise ValueError(
                f"reservation_mode {reservation_mode!r} conflicts with trace component {comp_mode!r}"
            )
        eff_mode = reservation_mode
    else:
        eff_mode = comp_mode or "lock_min_followup"

    positive = 0.95
    if "positive" in comps:
        positive = float(_parse_component_scalar(comps["positive"]))
        if not 0.0 <= positive <= 1.0:
            raise ValueError(f"invalid positive threshold in trace components: {positive}")

    adm_comp = comps.get("admission")
    is_default_adm = adm_comp in (None, "MarginalAdmission", '"MarginalAdmission"')
    check_adm = is_default_adm if enforce_default_admission is None else enforce_default_admission
    return eff_mode, positive, check_adm


def _probs_equal(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)


def _expected_marginal_top_k(
    decisions: dict[str, dict[str, Any]], contract: QueryContract
) -> tuple[str, ...]:
    order: list[tuple[float, str]] = []
    for cid, d in decisions.items():
        if (
            not d["eligible"]
            or d["probability"] is None
            or (d["source"] == "prior" and not contract.allow_prior)
        ):
            continue
        p = float(d["probability"])
        if contract.gain(p) >= -1e-15:
            order.append((-p, cid))
    return tuple(cid for _, cid in sorted(order)[: contract.limit])


def audit_trace(
    trace_or_outcome: RunOutcome | dict[str, Any] | str | Path,
    bundle: ReplayBundle,
    *,
    curves: dict | None = None,
    reservation_mode: ReservationMode | None = None,
    enforce_default_admission: bool | None = None,
) -> TraceAuditReport:
    """Independently verify every wave's billing, commitments, evidence, Top-K, and stopping."""
    doc = _load_doc(trace_or_outcome)
    _require_fields(doc, REQUIRED_OUTCOME_FIELDS, "outcome")
    _require_fields(
        doc["contract"],
        (
            "budget",
            "limit",
            "utility_floor",
            "epsilon",
            "reference",
            "weights",
            "allow_prior",
            "wave_size",
        ),
        "contract",
    )

    c_args = dict(doc["contract"])
    c_args["budget"] = inf if c_args["budget"] is None else float(c_args["budget"])
    c_args["weights"] = tuple(c_args["weights"])
    contract = QueryContract(**c_args)
    curves = dict(curves or {})
    eff_mode, positive, check_default_adm = _resolve_audit_settings(
        doc, reservation_mode, enforce_default_admission
    )

    candidates = {c.candidate_id: c for c in bundle.candidates}
    actions_by_key = {a.key: a for a in bundle.actions}
    obs_by_key = {o.key: o for o in bundle.observations}
    point_by_tier_cid = {(a.tier, a.members[0]): a for a in bundle.actions if a.kind == "S0"}

    def estimate_cost(a) -> float:
        fn = curves.get((a.tier, a.kind))
        val = float(fn(a.tokens)) if fn is not None else a.cost
        if not isfinite(val) or val < 0:
            raise ValueError(f"invalid estimated cost {val} for {a.key}")
        return val

    paid_keys: set[str] = set()
    paid_aux_keys: set[str] = set()
    sample_paid_by_feat: dict[str, float] = defaultdict(float)
    revealed_cids_by_feat: dict[str, set[str]] = defaultdict(set)
    full_paid_feats: set[str] = set()
    requested_keys: set[str] = set()
    paid_charges: list[float] = []
    spent = 0.0
    predicted_total = 0.0
    s4_entities_seen: set[tuple[str, str]] = set()
    feature_cost_map = {str(k): float(v) for k, v in (bundle.feature_costs or ())}
    paid_feature_set = {k for k, v in feature_cost_map.items() if v > 0.0}
    has_all_entities = bool(candidates) and all(bool(c.entities) for c in candidates.values())
    all_entity_units = (
        {e for c in candidates.values() for e in c.entities} if has_all_entities else set()
    )

    def expected_sample_fee(feat_name: str, unlocked_cids: tuple[str, ...]) -> float:
        total = float(feature_cost_map.get(feat_name, 0.0))
        if total <= 0.0 or not candidates or not unlocked_cids:
            return 0.0
        already = revealed_cids_by_feat[feat_name]
        rem_cap = max(0.0, total - sample_paid_by_feat[feat_name])
        if has_all_entities:
            paid_units = {e for cid in already for e in candidates[cid].entities}
            new_units = {e for cid in unlocked_cids for e in candidates[cid].entities} - paid_units
            frac = (len(new_units) / len(all_entity_units)) if all_entity_units else 0.0
        else:
            frac = len(unlocked_cids) / len(candidates)
        return min(rem_cap, total * frac)

    # Independent four-term ledger state carried across waves
    committed_map: dict[str, float] = {}
    pending_order: list[str] = []
    expected_all_unfulfilled: list[tuple[str, str, float, float]] = []

    def available_budget(new_map: dict[str, float] | None = None) -> float:
        return (
            contract.budget - spent - fsum(committed_map.values()) - fsum((new_map or {}).values())
        )

    def commit_followups(follow_specs: list[Any], new_map: dict[str, float] | None = None) -> None:
        if eff_mode == "best_effort":
            return
        for fp in sorted(follow_specs, key=lambda act: (estimate_cost(act), act.members[0])):
            if fp.key in paid_keys or fp.key in committed_map or (new_map and fp.key in new_map):
                continue
            c_fp = estimate_cost(fp)
            if available_budget(new_map) + 1e-12 >= c_fp:
                committed_map[fp.key] = c_fp

    # Initialize decisions from candidate priors + any pre-wave deterministic rule decisions
    decisions: dict[str, dict[str, Any]] = {
        cid: {
            "candidate_id": cid,
            "probability": c.prior,
            "source": "prior",
            "dependencies": (),
            "triggered_by": (),
            "eligible": True,
        }
        for cid, c in candidates.items()
    }
    if len(doc["decisions"]) != len(candidates):
        raise ValueError("final decisions count does not match candidate domain size")
    for d in doc["decisions"]:
        _require_fields(d, REQUIRED_DECISION_FIELDS, "final decisions")

    initial_rules: dict[str, dict[str, Any]] = {}

    def check_screening(update, previous, paid):
        source = update["source"]
        deps = tuple(update["dependencies"])
        p = update["probability"]
        if (
            previous["source"] != "prior"
            or update.get("triggered_by")
            or p is None
            or not 0 <= p <= 1
            or (not update["eligible"] and (source != "proxy" or p != 0))
            or (source == "proxy" and (not deps or not deps[0].startswith("proxy:")))
            or any(key not in paid for key in deps[int(source == "proxy") :])
        ):
            raise ValueError(f"invalid {source} evidence on {update['candidate_id']}")

    rule_records = doc["traces"][0].get("updates", ()) if doc["traces"] else doc["decisions"]
    for r in rule_records:
        _require_fields(r, REQUIRED_DECISION_FIELDS, "initial rule decisions")
        if r["source"] == "proxy" and not doc["traces"]:
            cid = r["candidate_id"]
            check_screening(r, decisions[cid], set())
            decisions[cid] = dict(r, dependencies=tuple(r["dependencies"]), triggered_by=())
        if r["source"] == "rule":
            cid = r["candidate_id"]
            if cid not in candidates or cid in initial_rules:
                raise ValueError(f"invalid or duplicate pre-wave rule decision for {cid}")
            deps = tuple(r["dependencies"])
            trig = tuple(r.get("triggered_by", ()))
            if not deps or trig or r["probability"] not in (0.0, 1.0) or not bool(r["eligible"]):
                raise ValueError(f"invalid pre-wave rule decision on {cid}")
            rec_rule = {
                "candidate_id": cid,
                "probability": float(r["probability"]),
                "source": "rule",
                "dependencies": deps,
                "triggered_by": (),
                "eligible": True,
            }
            initial_rules[cid] = rec_rule
            decisions[cid] = dict(rec_rule)

    for idx, w in enumerate(doc["traces"]):
        _require_fields(w, REQUIRED_WAVE_FIELDS, f"wave[{idx}]")
        if w["wave"] != idx:
            raise ValueError(f"non-sequential wave index {w['wave']} at {idx}")
        _require_fields(w["reserved"], REQUIRED_BALANCE_FIELDS, f"wave[{idx}].reserved")
        _require_fields(w["settled"], REQUIRED_BALANCE_FIELDS, f"wave[{idx}].settled")

        dispatched = w["dispatched"]
        observations = w["observations"]
        proposed = list(w["proposed"])
        rejected = [tuple(pair) for pair in w["rejected"]]
        if len(dispatched) > contract.wave_size:
            raise ValueError(f"wave[{idx}] exceeded wave_size {contract.wave_size}")
        if len(dispatched) != len(observations):
            raise ValueError(f"wave[{idx}] observation count mismatch")

        prior_settled = spent
        expected_wave_unfulfilled: list[tuple[str, str, float, float]] = []

        # Step A: Start-of-wave overspend check on existing committed pending verifications
        if pending_order:
            for p_key in pending_order:
                if p_key in committed_map:
                    prior_c = committed_map[p_key]
                    spec_p = actions_by_key[p_key]
                    est_p = estimate_cost(spec_p)
                    if est_p > available_budget() + prior_c + 1e-12:
                        committed_map.pop(p_key)
                        rec_uf = (p_key, spec_p.members[0], prior_c, est_p)
                        expected_wave_unfulfilled.append(rec_uf)
                        expected_all_unfulfilled.append(rec_uf)

        # Step B: Reconstruct pre-dispatch reservation across auxiliary charges + proposed actions
        new_map: dict[str, float] = {}
        aux_charges = [tuple(pair) for pair in w.get("auxiliary_charges", ())]
        aux_key_set = {str(pair[0]) for pair in aux_charges}
        raw_reveals = [tuple(pair) for pair in w.get("feature_reveals", ())]
        wave_reveal_map: dict[str, tuple[str, ...]] = {}
        for rev_key_raw, rev_cids_raw in raw_reveals:
            rev_key = str(rev_key_raw)
            if (
                rev_key in wave_reveal_map
                or rev_key not in aux_key_set
                or not rev_key.startswith(("feature_sample:", "feature:"))
                or not isinstance(rev_cids_raw, (list, tuple))
            ):
                raise ValueError(f"wave[{idx}] invalid or unbilled feature_reveals key {rev_key!r}")
            rev_cids = tuple(str(x) for x in rev_cids_raw)
            if len(set(rev_cids)) != len(rev_cids) or any(
                cid not in candidates for cid in rev_cids
            ):
                raise ValueError(
                    f"wave[{idx}] invalid candidate scope in feature_reveals {rev_key!r}"
                )
            wave_reveal_map[rev_key] = rev_cids
        for aux_key, aux_cost_raw in aux_charges:
            aux_cost = float(aux_cost_raw)
            if (
                not isinstance(aux_key, str)
                or not aux_key
                or aux_key in actions_by_key
                or aux_key in paid_aux_keys
                or aux_key in new_map
                or not isfinite(aux_cost)
                or aux_cost < 0
            ):
                raise ValueError(f"wave[{idx}] invalid or duplicate auxiliary charge {aux_key!r}")
            if aux_key.startswith("feature_sample:"):
                parts = aux_key.removeprefix("feature_sample:").split(":")
                if len(parts) != 2 or not parts[0] or parts[1] != f"w{idx}":
                    raise ValueError(
                        f"wave[{idx}] feature_sample key {aux_key!r} must have ':w{idx}' suffix"
                    )
                feat_name = parts[0]
                if feat_name in full_paid_feats:
                    raise ValueError(
                        f"wave[{idx}] invalid or post-full feature_sample charge {aux_key!r}"
                    )
                if feat_name in feature_cost_map and feature_cost_map[feat_name] > 0.0:
                    if aux_key not in wave_reveal_map:
                        raise ValueError(
                            f"wave[{idx}] missing feature_reveals record for {aux_key!r}"
                        )
                    unlocked = wave_reveal_map[aux_key]
                    if not unlocked or revealed_cids_by_feat[feat_name].intersection(unlocked):
                        raise ValueError(
                            f"wave[{idx}] empty or overlapping feature_sample scope for {aux_key!r}"
                        )
                    exp_fee = expected_sample_fee(feat_name, unlocked)
                    if not isclose(aux_cost, exp_fee, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError(
                            f"wave[{idx}] feature_sample charge {aux_cost} != expected {exp_fee}"
                        )
            elif aux_key.startswith("feature:"):
                feat_name = aux_key.removeprefix("feature:")
                if not feat_name or feat_name in full_paid_feats:
                    raise ValueError(f"wave[{idx}] duplicate full feature charge {aux_key!r}")
                if feat_name in feature_cost_map and feature_cost_map[feat_name] > 0.0:
                    expected_rem = max(
                        0.0, feature_cost_map[feat_name] - sample_paid_by_feat[feat_name]
                    )
                    if not isclose(aux_cost, expected_rem, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError(
                            f"wave[{idx}] feature charge {aux_cost} != remaining {expected_rem}"
                        )
                    if aux_key not in wave_reveal_map:
                        raise ValueError(
                            f"wave[{idx}] missing feature_reveals record for {aux_key!r}"
                        )
                    expected_unlocked = tuple(
                        sorted(set(candidates) - revealed_cids_by_feat[feat_name])
                    )
                    if tuple(sorted(wave_reveal_map[aux_key])) != expected_unlocked:
                        raise ValueError(
                            f"wave[{idx}] full feature unlock scope mismatch for {aux_key!r}"
                        )
            if available_budget(new_map) + 1e-12 < aux_cost:
                raise ValueError(f"wave[{idx}] auxiliary charge {aux_key} exceeded budget")
            new_map[aux_key] = aux_cost
        disp_idx = 0
        rej_idx = 0
        covered_in_wave: set[str] = set()

        for p_key in proposed:
            if p_key not in actions_by_key:
                raise ValueError(f"wave[{idx}] proposed unregistered action {p_key}")
            if disp_idx < len(dispatched) and dispatched[disp_idx]["key"] == p_key:
                a_dict = dispatched[disp_idx]
                o_dict = observations[disp_idx]
                disp_idx += 1
                spec = actions_by_key[p_key]
                if (
                    a_dict["kind"] != spec.kind
                    or a_dict["tier"] != spec.tier
                    or tuple(a_dict["members"]) != spec.members
                    or a_dict["tokens"] != spec.tokens
                    or not isclose(a_dict["cost"], spec.cost, rel_tol=1e-12, abs_tol=1e-12)
                ):
                    raise ValueError(f"wave[{idx}] altered ActionSpec {p_key}")
                if p_key in paid_keys or p_key in requested_keys or p_key in new_map:
                    raise ValueError(f"wave[{idx}] duplicate dispatch/charge for {p_key}")
                expected_obs = obs_by_key[p_key]
                if (
                    o_dict["key"] != p_key
                    or tuple(o_dict["probabilities"]) != expected_obs.probabilities
                    or bool(o_dict["invalid"]) != expected_obs.invalid
                    or bool(o_dict["overflow"]) != expected_obs.overflow
                    or o_dict.get("card_seconds") != expected_obs.card_seconds
                    or o_dict.get("error", "") != expected_obs.error
                    or o_dict.get("label_mass") != expected_obs.label_mass
                    or (expected_obs.card_seconds is not None)
                    != doc.get("budget_mode", "").startswith("measured")
                ):
                    raise ValueError(f"wave[{idx}] tampered observation for {p_key}")
                if spec.kind in ("S1", "S2") and covered_in_wave.intersection(spec.members):
                    raise ValueError(f"wave[{idx}] overlapping group members dispatched in {p_key}")
                if spec.kind in ("S1", "S2"):
                    req_paid = group_required_paid_features(spec.bucket, paid_feature_set)
                    # Note: an auxiliary `feature:<name>` charge in the SAME wave unlocks before dispatch
                    in_wave_full = {
                        str(ak).removeprefix("feature:")
                        for ak, _ in aux_charges
                        if str(ak).startswith("feature:")
                    }
                    missing_f = [
                        f for f in req_paid if f not in full_paid_feats and f not in in_wave_full
                    ]
                    if missing_f:
                        raise ValueError(
                            f"wave[{idx}] dispatched group {p_key} before materializing paid feature {missing_f}"
                        )
                if spec.kind == "S4":
                    atom_id = (spec.tier, spec.entity_key)
                    if atom_id in s4_entities_seen:
                        raise ValueError(
                            f"wave[{idx}] duplicate S4 entity materialization {atom_id}"
                        )
                    s4_entities_seen.add(atom_id)

                imm = estimate_cost(spec)
                c_commit = 0.0
                c_min = imm
                is_struct_cal_wave = str(w.get("reason", "")).startswith(
                    ("structure_cal_group/", "batched/structure_cal_group/")
                )
                paired_cal_group = False
                if spec.kind in ("S1", "S2"):
                    fresh = [
                        point_by_tier_cid[spec.tier, m]
                        for m in spec.members
                        if point_by_tier_cid[spec.tier, m].key not in paid_keys
                        and point_by_tier_cid[spec.tier, m].key not in pending_order
                        and decisions[m]["source"] not in ("rule", "S0")
                    ]
                    all_same_tier_s0 = len(spec.members) >= 2 and all(
                        decisions[m]["source"] == "rule"
                        or (
                            point_by_tier_cid[spec.tier, m].key in paid_keys
                            and decisions[m]["source"] in ("S0", "invalid")
                        )
                        for m in spec.members
                    )
                    if is_struct_cal_wave and not fresh and all_same_tier_s0:
                        paired_cal_group = True
                    else:
                        known_open = any(
                            point_by_tier_cid[spec.tier, m].key in paid_keys
                            and (decisions[m]["probability"] or 0.0) >= positive
                            and contract.gain(float(decisions[m]["probability"] or 0.0)) >= 0.0
                            for m in spec.members
                        )
                        if not fresh or len(spec.members) == 1 or (spec.kind == "S1" and known_open):
                            raise ValueError(
                                f"wave[{idx}] dispatched degenerate/already-open group {p_key}"
                            )
                        min_f = min(estimate_cost(fp) for fp in fresh)
                        max_f = fsum(estimate_cost(fp) for fp in fresh)
                        if spec.kind == "S2" and not contract.allow_prior:
                            c_min = imm + (max_f if eff_mode == "cover_max_branch" else min_f)
                            if eff_mode == "lock_min_followup":
                                c_commit = min_f
                            elif eff_mode == "cover_max_branch":
                                c_commit = max_f
                        elif eff_mode == "cover_max_branch":
                            c_commit = max_f
                            c_min = imm + c_commit

                prior_c = committed_map.get(p_key, 0.0)
                if available_budget(new_map) + prior_c + 1e-12 < c_min:
                    raise ValueError(
                        f"wave[{idx}] dispatched {p_key} violating C_min "
                        f"({c_min} > {available_budget(new_map) + prior_c})"
                    )
                if p_key in committed_map:
                    if c_commit > 0:
                        raise ValueError(f"wave[{idx}] committed action {p_key} added followup")
                    committed_map.pop(p_key)
                elif c_commit > 0:
                    committed_map[p_key] = c_commit
                new_map[p_key] = imm
                if spec.kind != "S4":
                    covered_in_wave.update(spec.members)
            elif rej_idx < len(rejected) and rejected[rej_idx][0] == p_key:
                _, reason = rejected[rej_idx]
                rej_idx += 1
                spec = actions_by_key[p_key]
                if reason in ("no residual", "singleton or already open"):
                    requested_keys.add(p_key)
                    fresh = [
                        point_by_tier_cid[spec.tier, m]
                        for m in spec.members
                        if point_by_tier_cid[spec.tier, m].key not in paid_keys
                        and point_by_tier_cid[spec.tier, m].key not in pending_order
                        and decisions[m]["source"] not in ("rule", "S0")
                    ]
                    for fp in fresh:
                        if fp.key not in pending_order:
                            pending_order.append(fp.key)
                    commit_followups(fresh, new_map)
                elif p_key in committed_map:
                    prior_c = committed_map.pop(p_key)
                    rec_uf = (p_key, spec.members[0], prior_c, estimate_cost(spec))
                    expected_wave_unfulfilled.append(rec_uf)
                    expected_all_unfulfilled.append(rec_uf)
            else:
                if len(dispatched) < contract.wave_size:
                    raise ValueError(
                        f"wave[{idx}] proposed action {p_key} neither dispatched nor rejected"
                    )
                break

        if disp_idx != len(dispatched) or rej_idx != len(rejected):
            raise ValueError(f"wave[{idx}] dispatched/rejected actions do not align with proposed")

        # Verify exact pre-dispatch 4-term Balance snapshot (`w["reserved"]`)
        res_bal = w["reserved"]
        expected_res_new = fsum(new_map.values())
        expected_res_committed = fsum(committed_map.values())
        if not isclose(res_bal["settled"], prior_settled, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"wave[{idx}] reserved.settled ({res_bal['settled']}) != {prior_settled}"
            )
        if res_bal["inflight"] != 0:
            raise ValueError(f"wave[{idx}] synchronous wave has non-zero pre-dispatch inflight")
        if not isclose(res_bal["new"], expected_res_new, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"wave[{idx}] reserved.new ({res_bal['new']}) != {expected_res_new}")
        if not isclose(res_bal["committed"], expected_res_committed, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"wave[{idx}] reserved.committed ({res_bal['committed']}) != "
                f"expected ({expected_res_committed})"
            )
        total_reserved = fsum(
            (res_bal["settled"], res_bal["inflight"], res_bal["committed"], res_bal["new"])
        )
        if (dispatched or aux_charges) and total_reserved > contract.budget + 1e-9:
            raise ValueError(
                f"wave[{idx}] violated budget reservation inequality: "
                f"{total_reserved} > {contract.budget}"
            )
        predicted_total += expected_res_new

        # Step C: Settle actual charges and reconstruct post-wave followup commitments
        for aux_key, _ in aux_charges:
            c_aux = new_map.pop(aux_key)
            paid_aux_keys.add(aux_key)
            paid_charges.append(c_aux)
            spent += c_aux
            if aux_key.startswith("feature_sample:"):
                feat_name = aux_key.removeprefix("feature_sample:").split(":", 1)[0]
                sample_paid_by_feat[feat_name] += c_aux
                revealed_cids_by_feat[feat_name].update(wave_reveal_map.get(aux_key, ()))
            elif aux_key.startswith("feature:"):
                feat_name = aux_key.removeprefix("feature:")
                full_paid_feats.add(feat_name)
                revealed_cids_by_feat[feat_name].update(wave_reveal_map.get(aux_key, ()))
        for a_dict in dispatched:
            key = a_dict["key"]
            spec = actions_by_key[key]
            new_map.pop(key)
            paid_keys.add(key)
            requested_keys.add(key)
            actual = obs_by_key[spec.key].card_seconds
            paid_charges.append(spec.cost if actual is None else actual)
            spent += paid_charges[-1]

        # Index wave updates and validate no group closure overwrites an established S0/rule
        updates_by_cid: dict[str, dict[str, Any]] = {}
        for u in w["updates"]:
            _require_fields(u, REQUIRED_DECISION_FIELDS, f"wave[{idx}].updates")
            cid = u["candidate_id"]
            if cid not in candidates:
                raise ValueError(f"wave[{idx}] updated unknown candidate {cid}")
            prior_src = (
                updates_by_cid[cid]["source"] if cid in updates_by_cid else decisions[cid]["source"]
            )
            if prior_src in ("S0", "rule") and str(u["source"]).endswith(":closed"):
                raise ValueError(
                    f"wave[{idx}] group closure {u['source']} overwrote direct {prior_src} on {cid}"
                )
            if cid in updates_by_cid:
                raise ValueError(f"wave[{idx}] duplicate update on candidate {cid}")
            updates_by_cid[cid] = u

        consumed_pending_updates: set[str] = set()
        for a_dict in dispatched:
            key = a_dict["key"]
            spec = actions_by_key[key]
            committed_map.pop(key, None)
            if spec.kind == "S0":
                if key in pending_order:
                    pending_order.remove(key)
            elif spec.kind in ("S1", "S2"):
                if is_struct_cal_wave:
                    for m in spec.members:
                        u = updates_by_cid.get(m)
                        if u is not None and key in tuple(u.get("dependencies", ())):
                            raise ValueError(
                                f"wave[{idx}] structure calibration group {key} modified decision on {m}"
                            )
                queued_specs = []
                for m in spec.members:
                    u = updates_by_cid.get(m)
                    if (
                        u is not None
                        and u["source"] == f"{spec.kind}:pending"
                        and tuple(u["dependencies"]) == (key,)
                    ):
                        consumed_pending_updates.add(m)
                        pt = point_by_tier_cid[spec.tier, m]
                        if pt.key not in paid_keys:
                            if pt.key not in pending_order:
                                pending_order.append(pt.key)
                            queued_specs.append(pt)
                commit_followups(queued_specs)
            elif spec.kind == "S4":
                queued_specs = []
                for m in spec.members:
                    u = updates_by_cid.get(m)
                    if (
                        u is not None
                        and m not in consumed_pending_updates
                        and u["source"] == "S4:pending"
                        and key in u["dependencies"]
                        and all(d in paid_keys for d in u["dependencies"])
                    ):
                        consumed_pending_updates.add(m)
                        pt = point_by_tier_cid[spec.tier, m]
                        if pt.key not in paid_keys:
                            if pt.key not in pending_order:
                                pending_order.append(pt.key)
                            queued_specs.append(pt)
                commit_followups(queued_specs)

        # Deferred S4 atoms can first become usable on the paid admission wave.
        for cid, u in updates_by_cid.items():
            if u["source"] != "S4:pending" or cid in consumed_pending_updates:
                continue
            dep = tuple(u["dependencies"])
            if (
                w.get("purpose") != "probe"
                or not dep
                or any(
                    k not in paid_keys
                    or actions_by_key[k].kind != "S4"
                    or cid not in actions_by_key[k].members
                    for k in dep
                )
            ):
                raise ValueError("unsupported deferred materialization")
            pt = point_by_tier_cid[actions_by_key[dep[0]].tier, cid]
            if pt.key not in pending_order and pt.key not in paid_keys:
                pending_order.append(pt.key)
                commit_followups([pt])
            consumed_pending_updates.add(cid)

        # Apply and validate all candidate updates in wave[idx]
        for cid, u in updates_by_cid.items():
            prev = decisions[cid]
            src = u["source"]
            prob = u["probability"]
            elig = bool(u["eligible"])
            deps = tuple(u["dependencies"])
            trig = tuple(u.get("triggered_by", ()))
            if src == "rule":
                init_r = initial_rules.get(cid)
                if (
                    idx != 0
                    or init_r is None
                    or prob is None
                    or not _probs_equal(float(prob), init_r["probability"])
                    or deps != init_r["dependencies"]
                    or trig != ()
                    or not elig
                ):
                    raise ValueError(f"wave[{idx}] cannot emit mid-wave rule decision on {cid}")
                continue
            if prev["source"] in ("S0", "rule") and src.endswith(":closed"):
                raise ValueError(
                    f"wave[{idx}] group closure {src} overwrote direct {prev['source']} on {cid}"
                )
            if src == "S0":
                if (
                    len(deps) != 1
                    or deps[0] not in paid_keys
                    or actions_by_key[deps[0]].kind != "S0"
                    or actions_by_key[deps[0]].members != (cid,)
                ):
                    raise ValueError(f"wave[{idx}] S0 decision on {cid} lacks valid paid S0 dep")
                if prob is None or not (0.0 <= float(prob) <= 1.0) or not elig:
                    raise ValueError(f"wave[{idx}] invalid S0 probability/eligibility on {cid}")
                for t_key in trig:
                    if t_key not in paid_keys or t_key in deps:
                        raise ValueError(
                            f"wave[{idx}] invalid or unseparated triggered_by {t_key} on {cid}"
                        )
            elif src.startswith("closure:"):
                if (
                    src not in ("closure:equivalence", "closure:strict_order")
                    or prev["source"] in ("rule", "S0", "invalid")
                    or not deps
                    or trig != deps
                    or prob not in (0.0, 1.0)
                    or not elig
                    or any(k not in paid_keys or actions_by_key[k].kind != "S0" for k in deps)
                ):
                    raise ValueError(f"wave[{idx}] unsupported closure evidence on {cid}")
            elif src == "prior" and trig:
                if (
                    not elig
                    or deps
                    or prob != candidates[cid].prior
                    or any(k not in paid_keys for k in trig)
                    or prev["source"] == "rule"
                ):
                    raise ValueError(f"wave[{idx}] invalid rollback on {cid}")
            elif src in ("proxy", "prior"):
                check_screening(u, prev, paid_keys)
            elif src == "invalid":
                if (
                    len(deps) != 1
                    or deps[0] not in paid_keys
                    or actions_by_key[deps[0]].kind != "S0"
                    or prob is not None
                    or elig
                ):
                    raise ValueError(f"wave[{idx}] malformed invalid S0 decision on {cid}")
            elif src == "S4":
                ents = candidates[cid].entities
                if not ents or len(deps) != len(dict.fromkeys(ents)) or trig:
                    raise ValueError(f"wave[{idx}] S4 decision on {cid} has invalid deps/triggers")
                if prob is None or not (0.0 <= float(prob) <= 1.0) or not elig:
                    raise ValueError(f"wave[{idx}] invalid S4 probability/eligibility on {cid}")
                if (
                    any(k not in paid_keys for k in deps)
                    or tuple(actions_by_key[k].entity_key for k in deps)
                    != tuple(dict.fromkeys(ents))
                    or len({actions_by_key[k].tier for k in deps}) != 1
                ):
                    raise ValueError(f"wave[{idx}] S4 entity coverage mismatch on {cid}")
                for d_key in deps:
                    if d_key not in paid_keys or actions_by_key[d_key].kind != "S4":
                        raise ValueError(
                            f"wave[{idx}] S4 decision on {cid} references unpaid entity"
                        )
            elif src in ("S1:closed", "S2:closed"):
                if (
                    len(deps) != 1
                    or deps[0] not in paid_keys
                    or prob != 0.0
                    or elig
                    or actions_by_key[deps[0]].kind != src[:2]
                    or cid not in actions_by_key[deps[0]].members
                ):
                    raise ValueError(f"wave[{idx}] malformed {src} decision on {cid}")
            elif src in ("S1:pending", "S2:pending", "S4:pending"):
                if (
                    cid not in consumed_pending_updates
                    or not deps
                    or any(d_key not in paid_keys for d_key in deps)
                    or prob is not None
                    or elig
                    or trig != deps
                ):
                    raise ValueError(f"wave[{idx}] malformed {src} pending update on {cid}")
            else:
                raise ValueError(f"wave[{idx}] unknown decision source {src!r} on {cid}")

            decisions[cid] = {
                "candidate_id": cid,
                "probability": None if prob is None else float(prob),
                "source": src,
                "dependencies": deps,
                "triggered_by": trig,
                "eligible": elig,
            }

        # Verify post-wave Balance snapshot (`w["settled"]`), pending queue, and wave unfulfilled
        set_bal = w["settled"]
        expected_settled = spent
        expected_set_committed = fsum(committed_map.values())
        if not isclose(set_bal["settled"], expected_settled, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"wave[{idx}] settled.settled ({set_bal['settled']}) != {expected_settled}"
            )
        if set_bal["inflight"] != 0 or set_bal["new"] != 0:
            raise ValueError(f"wave[{idx}] post-settlement inflight/new not cleared")
        if not isclose(set_bal["committed"], expected_set_committed, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"wave[{idx}] settled.committed ({set_bal['committed']}) != "
                f"expected ({expected_set_committed})"
            )
        if list(w["pending"]) != pending_order:
            raise ValueError(
                f"wave[{idx}] pending queue {list(w['pending'])} != expected {pending_order}"
            )

        wave_ufs = w.get("unfulfilled", ())
        if len(wave_ufs) != len(expected_wave_unfulfilled):
            raise ValueError(f"wave[{idx}] unfulfilled commitment count mismatch")
        for uf, (ek, ecid, ecomm, ereq) in zip(wave_ufs, expected_wave_unfulfilled, strict=True):
            if (
                uf["action_key"] != ek
                or uf["candidate_id"] != ecid
                or not isclose(uf["committed"], ecomm, rel_tol=1e-12, abs_tol=1e-12)
                or not isclose(uf["required"], ereq, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError(f"wave[{idx}] unfulfilled commitment record mismatch")

        # Verify wave return set (eligibility + S2 confirmation + exact Top-K under default rule)
        _verify_return_set(
            w["returned"],
            decisions,
            contract,
            actions_by_key,
            paid_keys,
            check_default_adm,
            f"wave[{idx}]",
        )

    # Final outcome cost, stopping accountability, pending queue, decisions, and return set checks
    total_cost = fsum(paid_charges)
    if not isclose(doc["cost"], total_cost, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"final outcome cost ({doc['cost']}) != sum of charges ({total_cost})")

    rem_budget = contract.budget - total_cost
    if doc["stop_reason"] == "complete" and (
        doc["pending"]
        or any(str(d.get("source", "")).endswith(":pending") for d in doc["decisions"])
    ):
        raise ValueError(
            "cannot report stop_reason='complete' with unresolved pending verifications"
        )
    if doc["stop_reason"] == "budget exhausted":
        for p_key in doc["pending"]:
            if p_key not in actions_by_key:
                raise ValueError(f"unknown pending action {p_key}")
            act = actions_by_key[p_key]
            if estimate_cost(act) <= rem_budget + 1e-12:
                raise ValueError(
                    f"stopped with 'budget exhausted' while pending action {p_key} "
                    f"(est={estimate_cost(act)}) was affordable (rem={rem_budget})"
                )

    if list(doc["pending"]) != pending_order:
        raise ValueError(f"final pending queue {list(doc['pending'])} != expected {pending_order}")

    # Step D: Post-loop remaining commitments must be accounted for in final `doc["unfulfilled"]`
    for act_key, prior_c in list(committed_map.items()):
        spec = actions_by_key[act_key]
        expected_all_unfulfilled.append((act_key, spec.members[0], prior_c, estimate_cost(spec)))
        committed_map.pop(act_key)

    if "unfulfilled" in doc:
        final_ufs = doc["unfulfilled"]
        if len(final_ufs) != len(expected_all_unfulfilled):
            raise ValueError("final unfulfilled commitment count mismatch")
        for uf, (ek, ecid, ecomm, ereq) in zip(final_ufs, expected_all_unfulfilled, strict=True):
            if (
                uf["action_key"] != ek
                or uf["candidate_id"] != ecid
                or not isclose(uf["committed"], ecomm, rel_tol=1e-12, abs_tol=1e-12)
                or not isclose(uf["required"], ereq, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError("final unfulfilled commitment record mismatch")

    final_decisions = {d["candidate_id"]: d for d in doc["decisions"]}
    if len(final_decisions) != len(doc["decisions"]) or final_decisions.keys() != candidates.keys():
        raise ValueError("final decisions do not cover candidate domain exhaustively")
    for cid, d in final_decisions.items():
        rec = decisions[cid]
        if (
            d["source"] != rec["source"]
            or tuple(d["dependencies"]) != rec["dependencies"]
            or tuple(d.get("triggered_by", ())) != rec["triggered_by"]
            or bool(d["eligible"]) != rec["eligible"]
            or not _probs_equal(d["probability"], rec["probability"])
        ):
            raise ValueError(f"final decision for {cid} diverges from wave updates")

    _verify_return_set(
        doc["returned"],
        decisions,
        contract,
        actions_by_key,
        paid_keys,
        check_default_adm,
        "final outcome",
    )

    overspend = max(0.0, total_cost - contract.budget)
    unjudged = sum(
        d["source"] == "prior" or d["probability"] is None for d in final_decisions.values()
    )
    return TraceAuditReport(
        waves=len(doc["traces"]),
        dispatched_calls=len(paid_keys),
        distinct_s4_entities=len(s4_entities_seen),
        predicted_reserved_total=predicted_total,
        actual_settled_total=total_cost,
        overspend=overspend,
        unjudged_count=unjudged,
        pending_count=len(doc["pending"]),
        unfulfilled_count=len(doc.get("unfulfilled", ())),
        stop_reason=doc["stop_reason"],
        auxiliary_charges_count=len(paid_aux_keys),
    )


def _verify_return_set(
    returned: list[str] | tuple[str, ...],
    decisions: dict[str, dict[str, Any]],
    contract: QueryContract,
    actions_by_key: dict[str, Any],
    paid_keys: set[str],
    check_default_adm: bool,
    context: str,
) -> None:
    ret_tuple = tuple(returned)
    if len(set(ret_tuple)) != len(ret_tuple):
        raise ValueError(f"{context}: duplicate candidate in returned set")
    if contract.limit is not None and len(ret_tuple) > contract.limit:
        raise ValueError(f"{context}: returned set exceeds LIMIT {contract.limit}")
    for cid in ret_tuple:
        if cid not in decisions:
            raise ValueError(f"{context}: unknown returned candidate {cid}")
        d = decisions[cid]
        if not d["eligible"] or d["probability"] is None:
            raise ValueError(f"{context}: ineligible or null-probability candidate {cid} returned")
        if d["source"] == "prior" and not contract.allow_prior:
            raise ValueError(f"{context}: prior candidate {cid} returned when allow_prior=False")
        if d["source"].startswith(("S1", "S2")):
            raise ValueError(
                f"{context}: candidate {cid} returned directly from {d['source']} without S0 confirmation"
            )
        if any(
            actions_by_key[t].kind == "S2" for t in d.get("triggered_by", ()) if t in actions_by_key
        ) and (
            d["source"] != "S0" or not d["dependencies"] or d["dependencies"][0] not in paid_keys
        ):
            raise ValueError(f"{context}: S2-triggered positive {cid} lacks paid S0 confirmation")
        if contract.gain(float(d["probability"])) < -1e-12:
            raise ValueError(f"{context}: returned candidate {cid} has negative marginal gain")
    if check_default_adm:
        expected_top_k = _expected_marginal_top_k(decisions, contract)
        if ret_tuple != expected_top_k:
            raise ValueError(
                f"{context}: returned {ret_tuple} diverges from expected Top-K {expected_top_k}"
            )
