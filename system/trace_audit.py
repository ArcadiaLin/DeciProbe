"""Policy-independent trace invariant verifier (§4.1).

Reconstructs billing, reservation inequalities, evidence monotonicity, S2 confirmation,
S4 distinct-entity billing, and stopping/pending accountability solely from the
query contract, public action catalog, wave trace, and paid observations — without
re-executing any scheduling policy.
"""

import json
from dataclasses import asdict, dataclass
from math import fsum, inf, isclose
from pathlib import Path
from typing import Any

from .contracts import QueryContract, ReplayBundle, RunOutcome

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
    missing = [k for k in required if k not in mapping]
    if missing:
        raise ValueError(f"trace missing required fields in {context}: {missing}")


def audit_trace(
    trace_or_outcome: RunOutcome | dict[str, Any] | str | Path,
    bundle: ReplayBundle,
    *,
    curves: dict | None = None,
) -> TraceAuditReport:
    """Independently verify every wave's billing, visibility, evidence, and stop invariants."""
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

    candidates = {c.candidate_id: c for c in bundle.candidates}
    actions_by_key = {a.key: a for a in bundle.actions}
    obs_by_key = {o.key: o for o in bundle.observations}
    point_by_tier_cid = {(a.tier, a.members[0]): a for a in bundle.actions if a.kind == "S0"}

    def estimate_cost(a) -> float:
        fn = curves.get((a.tier, a.kind))
        return float(fn(a.tokens)) if fn is not None else a.cost

    paid_keys: set[str] = set()
    paid_charges: list[float] = []
    predicted_total = 0.0
    s4_entities_seen: set[tuple[str, str]] = set()

    # Reconstruct candidate decision state starting from prior/rule decisions present before wave 0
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
    # Pre-wave deterministic rule decisions (if any) have source == "rule" and no paid action key
    for d in doc["decisions"]:
        if d["source"] == "rule":
            if not d.get("dependencies"):
                raise ValueError(f"rule decision for {d['candidate_id']} missing evidence id")
            decisions[d["candidate_id"]] = dict(d)

    prev_committed_keys: set[str] = set()

    for idx, w in enumerate(doc["traces"]):
        _require_fields(w, REQUIRED_WAVE_FIELDS, f"wave[{idx}]")
        if w["wave"] != idx:
            raise ValueError(f"non-sequential wave index {w['wave']} at {idx}")
        _require_fields(w["reserved"], REQUIRED_BALANCE_FIELDS, f"wave[{idx}].reserved")
        _require_fields(w["settled"], REQUIRED_BALANCE_FIELDS, f"wave[{idx}].settled")

        dispatched = w["dispatched"]
        observations = w["observations"]
        if len(dispatched) > contract.wave_size:
            raise ValueError(f"wave[{idx}] exceeded wave_size {contract.wave_size}")
        if len(dispatched) != len(observations):
            raise ValueError(f"wave[{idx}] observation count mismatch")

        prior_settled = fsum(paid_charges)
        wave_pred_new = 0.0
        for a_dict, o_dict in zip(dispatched, observations, strict=True):
            key = a_dict["key"]
            if key not in actions_by_key:
                raise ValueError(f"wave[{idx}] dispatched unregistered action {key}")
            spec = actions_by_key[key]
            if (
                a_dict["kind"] != spec.kind
                or a_dict["tier"] != spec.tier
                or tuple(a_dict["members"]) != spec.members
                or a_dict["tokens"] != spec.tokens
                or not isclose(a_dict["cost"], spec.cost, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise ValueError(f"wave[{idx}] altered ActionSpec {key}")
            if key in paid_keys:
                raise ValueError(f"wave[{idx}] duplicate dispatch/charge for {key}")
            expected_obs = obs_by_key[key]
            if (
                o_dict["key"] != key
                or tuple(o_dict["probabilities"]) != expected_obs.probabilities
                or bool(o_dict["invalid"]) != expected_obs.invalid
                or bool(o_dict["overflow"]) != expected_obs.overflow
            ):
                raise ValueError(f"wave[{idx}] tampered observation for {key}")
            if spec.kind == "S4":
                atom_id = (spec.tier, spec.entity_key)
                if atom_id in s4_entities_seen:
                    raise ValueError(f"wave[{idx}] duplicate S4 entity materialization {atom_id}")
                s4_entities_seen.add(atom_id)
            if spec.kind == "S2" and not contract.allow_prior:
                fresh_s0 = [
                    point_by_tier_cid[spec.tier, m]
                    for m in spec.members
                    if point_by_tier_cid[spec.tier, m].key not in paid_keys
                    and decisions[m]["source"] not in ("rule", "S0")
                ]
                if not fresh_s0:
                    raise ValueError(f"wave[{idx}] dispatched S2 with zero unresolved members")
                c_min = estimate_cost(spec) + min(estimate_cost(p) for p in fresh_s0)
                rem_before = contract.budget - prior_settled
                if c_min > rem_before + 1e-12:
                    raise ValueError(
                        f"wave[{idx}] dispatched S2 violating C_min ({c_min} > {rem_before})"
                    )

            est = estimate_cost(spec)
            wave_pred_new += est
            predicted_total += est
            paid_keys.add(key)
            paid_charges.append(spec.cost)

        # Verify 4-term reservation inequality before dispatch
        res_bal = w["reserved"]
        if not isclose(res_bal["settled"], prior_settled, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"wave[{idx}] reserved.settled mismatch")
        if not isclose(res_bal["new"], wave_pred_new, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"wave[{idx}] reserved.new ({res_bal['new']}) != {wave_pred_new}")
        if res_bal["inflight"] != 0:
            raise ValueError(f"wave[{idx}] synchronous wave has non-zero pre-dispatch inflight")
        total_reserved = fsum(
            (res_bal["settled"], res_bal["inflight"], res_bal["committed"], res_bal["new"])
        )
        if dispatched and total_reserved > contract.budget + 1e-9:
            raise ValueError(
                f"wave[{idx}] violated budget reservation inequality: {total_reserved} > {contract.budget}"
            )

        # Verify post-wave settlement balance
        set_bal = w["settled"]
        expected_settled = fsum(paid_charges)
        if not isclose(set_bal["settled"], expected_settled, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                f"wave[{idx}] settled total ({set_bal['settled']}) != {expected_settled}"
            )
        if set_bal["inflight"] != 0 or set_bal["new"] != 0:
            raise ValueError(f"wave[{idx}] post-settlement inflight/new not cleared")
        if set_bal["committed"] < -1e-12:
            raise ValueError(f"wave[{idx}] negative committed balance")
        if set_bal["committed"] > 0 and not w["pending"]:
            raise ValueError(
                f"wave[{idx}] holds positive committed balance with empty pending queue"
            )

        # Verify evidence updates: monotonicity, provenance, dependencies vs triggered_by
        for u in w["updates"]:
            cid = u["candidate_id"]
            if cid not in candidates:
                raise ValueError(f"wave[{idx}] updated unknown candidate {cid}")
            prev = decisions[cid]
            src = u["source"]
            deps = tuple(u["dependencies"])
            trig = tuple(u.get("triggered_by", ()))
            if prev["source"] in ("S0", "rule") and src.endswith(":closed"):
                raise ValueError(
                    f"wave[{idx}] group closure {src} overwrote direct {prev['source']} on {cid}"
                )
            if src == "S0":
                if (
                    len(deps) != 1
                    or deps[0] not in paid_keys
                    or actions_by_key[deps[0]].kind != "S0"
                ):
                    raise ValueError(f"wave[{idx}] S0 decision on {cid} lacks paid S0 dependency")
                if actions_by_key[deps[0]].members != (cid,):
                    raise ValueError(f"wave[{idx}] S0 dependency member mismatch on {cid}")
                for t_key in trig:
                    if t_key not in paid_keys or t_key in deps:
                        raise ValueError(
                            f"wave[{idx}] invalid or unseparated triggered_by {t_key} on {cid}"
                        )
            elif src == "S4":
                ents = candidates[cid].entities
                if not ents or len(deps) != len(dict.fromkeys(ents)):
                    raise ValueError(f"wave[{idx}] S4 decision on {cid} has wrong entity dep count")
                for d_key in deps:
                    if d_key not in paid_keys or actions_by_key[d_key].kind != "S4":
                        raise ValueError(
                            f"wave[{idx}] S4 decision on {cid} references unpaid entity"
                        )
            elif src in ("S1:closed", "S2:closed", "S1:pending", "S2:pending", "S4:pending") and (
                not deps or any(d_key not in paid_keys for d_key in deps)
            ):
                raise ValueError(f"wave[{idx}] {src} on {cid} references unpaid parent {deps}")
            decisions[cid] = {
                "candidate_id": cid,
                "probability": u["probability"],
                "source": src,
                "dependencies": deps,
                "triggered_by": trig,
                "eligible": bool(u["eligible"]),
            }

        # Verify wave return set against Rule 1 & S2 confirmation invariant
        _verify_return_set(
            w["returned"], decisions, contract, actions_by_key, paid_keys, f"wave[{idx}]"
        )
        prev_committed_keys = set(w["pending"]) if set_bal["committed"] > 0 else set()

    # Final outcome checks
    total_cost = fsum(paid_charges)
    if not isclose(doc["cost"], total_cost, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError(f"final outcome cost ({doc['cost']}) != sum of charges ({total_cost})")

    final_decisions = {d["candidate_id"]: d for d in doc["decisions"]}
    if final_decisions.keys() != candidates.keys():
        raise ValueError("final decisions do not cover candidate domain exhaustively")
    for cid, d in final_decisions.items():
        rec = decisions[cid]
        if (
            d["source"] != rec["source"]
            or tuple(d["dependencies"]) != rec["dependencies"]
            or bool(d["eligible"]) != rec["eligible"]
        ):
            raise ValueError(f"final decision for {cid} diverges from wave updates")

    _verify_return_set(
        doc["returned"], decisions, contract, actions_by_key, paid_keys, "final outcome"
    )

    # Check stopping accountability: no affordable committed pending item left unexecuted on budget exhaustion
    rem_budget = contract.budget - total_cost
    if doc["stop_reason"] == "budget exhausted":
        for p_key in doc["pending"]:
            act = actions_by_key[p_key]
            if estimate_cost(act) <= rem_budget + 1e-12:
                raise ValueError(
                    f"stopped with 'budget exhausted' while pending action {p_key} "
                    f"(est={estimate_cost(act)}) was affordable (rem={rem_budget})"
                )
    if prev_committed_keys and doc["stop_reason"] == "budget exhausted":
        # Any unexecuted previously-committed item must either be explained in unfulfilled or unaffordable
        for p_key in prev_committed_keys & set(doc["pending"]):
            act = actions_by_key[p_key]
            if estimate_cost(act) <= rem_budget + 1e-12:
                raise ValueError(
                    f"committed pending action {p_key} abandoned despite sufficient balance"
                )

    overspend = max(0.0, total_cost - contract.budget)
    unjudged = sum(
        d["source"] == "prior" or d["probability"] is None for d in final_decisions.values()
    )
    return TraceAuditReport(
        waves=len(doc["traces"]),
        dispatched_calls=len(paid_charges),
        distinct_s4_entities=len(s4_entities_seen),
        predicted_reserved_total=predicted_total,
        actual_settled_total=total_cost,
        overspend=overspend,
        unjudged_count=unjudged,
        pending_count=len(doc["pending"]),
        unfulfilled_count=len(doc.get("unfulfilled", ())),
        stop_reason=doc["stop_reason"],
    )


def _verify_return_set(
    returned: list[str] | tuple[str, ...],
    decisions: dict[str, dict[str, Any]],
    contract: QueryContract,
    actions_by_key: dict[str, Any],
    paid_keys: set[str],
    context: str,
) -> None:
    if len(set(returned)) != len(returned):
        raise ValueError(f"{context}: duplicate candidate in returned set")
    if contract.limit is not None and len(returned) > contract.limit:
        raise ValueError(f"{context}: returned set exceeds LIMIT {contract.limit}")
    for cid in returned:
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
