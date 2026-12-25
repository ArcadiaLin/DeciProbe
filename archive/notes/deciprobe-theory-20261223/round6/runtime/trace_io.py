"""Portable evidence for a single round-six Run. No model or backend is serialized.

Only read JSON data. A digest detects inconsistent copies, not a forged origin.
The caller supplies the trusted query, public request menu, catalog and tariff.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from hashlib import sha256
from math import inf, isfinite, isnan

from system.contracts import Observation

from .check import check
from .finish import Frozen
from .session import Run

_SCHEMA = "deciprobe.round6.trace.v2"
_SAFE = (1 << 53) - 1
_FLOATS = {"+inf": inf, "-inf": -inf, "nan": float("nan")}


def _require(ok, what):
    if not ok:
        raise ValueError(f"invalid trace: {what}")


def _record(obj, required, optional=""):
    names = set(required.split())
    _require(
        type(obj) is dict and names <= obj.keys() <= (names | set(optional.split())),
        "missing or unknown record fields",
    )


def _encode(x):
    """Ordinary records stay readable. Reserve dollar-prefixed keys for typed nodes."""
    t = type(x)
    if x is None or t in (str, bool):
        return x
    if t is int:
        return x if abs(x) <= _SAFE else {"$int": str(x)}
    if t is float:
        if isfinite(x):
            return x
        return {"$float": "nan" if isnan(x) else "+inf" if x > 0 else "-inf"}
    if t is list:
        return [_encode(v) for v in x]
    if t is tuple:
        return {"$tuple": [_encode(v) for v in x]}
    if t is dict:
        if all(type(k) is str and not k.startswith("$") for k in x):
            return {k: _encode(v) for k, v in x.items()}
        # Allow tuple-indexed diagnostics without coercing keys to strings.
        _require(all(_key(k) for k in x), "invalid diagnostic map key")
        return {"$map": [[_encode(k), _encode(v)] for k, v in x.items()]}
    raise ValueError("invalid trace: unsupported value type")


def _key(x):
    return type(x) in (str, int) or (type(x) is tuple and all(_key(k) for k in x))


def _decode(x, depth=0):
    """No dynamic object hooks. Only exact built-in JSON types are accepted."""
    _require(depth < 96, "excessive nesting")
    t = type(x)
    if x is None or t in (str, bool):
        return x
    if t is int:
        _require(abs(x) <= _SAFE, "untagged large integer")
        return x
    if t is float:
        _require(isfinite(x), "untagged non-finite float")
        return x
    if t is list:
        return [_decode(v, depth + 1) for v in x]
    _require(t is dict and all(type(k) is str for k in x), "non-JSON value")
    if not any(k.startswith("$") for k in x):
        return {k: _decode(v, depth + 1) for k, v in x.items()}
    _require(len(x) == 1, "ambiguous tag")
    tag, value = next(iter(x.items()))
    if tag == "$float":
        _require(type(value) is str and value in _FLOATS, "float tag")
        return _FLOATS[value]
    if tag == "$int":
        _require(type(value) is str, "integer tag")
        n = int(value)
        _require(abs(n) > _SAFE and str(n) == value, "noncanonical integer")
        return n
    if tag == "$tuple":
        _require(type(value) is list, "tuple tag")
        return tuple(_decode(v, depth + 1) for v in value)
    _require(tag == "$map" and type(value) is list, "unknown tag")
    result = {}
    for row in value:
        _require(type(row) is list and len(row) == 2, "mapping entry")
        k = _decode(row[0], depth + 1)
        _require(_key(k) and k not in result, "duplicate or invalid mapping key")
        result[k] = _decode(row[1], depth + 1)
    _require(
        any(type(k) is not str or k.startswith("$") for k in result), "unnecessary mapping tag"
    )
    return result


def _pairs(items):
    record = {}
    for k, v in items:
        _require(k not in record, "duplicate JSON property")
        record[k] = v
    return record


def _constant(_):
    raise ValueError("invalid trace: non-JSON number")


def _json(encoded):
    return json.dumps(
        encoded, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _hash(encoded):
    return sha256(_json(encoded)).hexdigest()


def _menu_hash(bundle):
    # Stream records in public order so full-domain jobs need no duplicate
    # materialization of the menu. LF is escaped in every JSON string.
    _require(not bundle.observations and not bundle.calibration, "non-public bundle")
    h = sha256()
    for field in fields(bundle):
        name = field.name
        if name in {"observations", "calibration"}:
            continue
        values = getattr(bundle, name)
        h.update(_json([name, len(values)]) + b"\n")
        for v in values:
            row = (
                {f.name: getattr(v, f.name) for f in fields(v)}
                if name in {"actions", "candidates"}
                else v
            )
            h.update(_json(_encode(row)) + b"\n")
    return h.hexdigest()


def _tariff_hash(job, bundle, cat, costs):
    # Bind even unexecuted menu prices. Read the public tariff directly, not
    # CostModel's mutable cache. Static fees already live in the action records.
    h = sha256()
    h.update(
        _json(_encode((costs.mode, costs.version, costs.context_limit, costs.reference_w))) + b"\n"
    )
    if costs.mode == "surface":
        tiers = set(job.controls.tiers or cat.tiers)
        kinds = {"S0", *job.controls.groups}
        shapes = {
            (a.tier, a.kind, a.tokens)
            for a in bundle.actions
            if a.tier in tiers
            and a.kind in kinds
            and costs.dispatchable(a)
            and (a.tier == job.q.reference.tier or a.tier in cat.platt)
        }
        for shape in sorted(shapes):
            fees = [
                float(costs.surface.call_cost(*shape, wave_size=w))
                for w in range(1, job.controls.widths[-1] + 1)
            ]
            for w, value in enumerate(fees, start=1):
                if getattr(costs, "_cache", {}).get((*shape, w), value) != value:
                    raise ValueError("cached tariff changed")
            h.update(_json(_encode((shape, fees))) + b"\n")
    return h.hexdigest()


def _inputs(job, bundle, cat, costs):
    return {
        "job_sha256": _hash(_encode(asdict(job))),
        "menu_sha256": _menu_hash(bundle),
        "candidates": len(bundle.candidates),
        "actions": len(bundle.actions),
        "task": cat.task,
        "catalog_version": cat.version,
        "pricing_mode": costs.mode,
        "pricing_version": costs.version,
        "pricing_sha256": _tariff_hash(job, bundle, cat, costs),
    }


def plan_binding(job, bundle, cat, costs, plan, scope):
    """Freeze the semantic inputs and selected control, with no live aliases."""
    if cat.version != cat.digest():
        raise ValueError("catalog changed while binding selection")
    if any(costs.batch_key(a) != a.tier for a in bundle.actions):
        raise ValueError("batching changed while binding selection")
    body = _inputs(job, bundle, cat, costs)
    body["quality_scope"] = scope
    body["selected"] = None if plan is None else asdict(plan)
    return _hash(_encode(body))


def _wave(wave):
    phase = wave["phase"]
    if phase == "materialize":
        _record(wave, "phase account charged_ns id remaining_witness_ns")
        return
    names = "phase account keys price reserve_ns follow_ns draw"
    if phase not in ("verify", "audit"):
        names += " remaining_witness_ns"
    if "error" in wave:
        _record(wave, names + " error")
        return
    if phase == "group" and ("verify" in wave or "branch" in wave):
        names += " branch verify"
    _record(wave, names + " charged_ns receipts")
    _require(type(wave["receipts"]) is tuple, "receipt tuple")
    for row in wave["receipts"]:
        _record(row, " ".join(f.name for f in fields(Observation)))
        _require(
            type(row["invalid"]) is bool
            and type(row["overflow"]) is bool
            and type(row["probabilities"]) is tuple,
            "receipt shape",
        )


def _route(record):
    _record(
        record,
        "phase quotes lambda winner runner_up terminal wave_lower_ns exec_room_ns",
        "truncated menu affine_price_intervals",
    )
    for offer in (record["winner"], record["runner_up"], *record.get("menu", ())):
        if offer is not None:
            _record(
                offer,
                "name value expected_s reserve_ns remaining_witness_ns net objective "
                "objective_value joint_lower per_second facts reserve_change_ns capacity",
            )
            _require(type(offer["facts"]) is dict, "route diagnostics")
            _require(type(offer["capacity"]) is int and offer["capacity"] > 0, "invalid capacity")
            facts = dict(offer["facts"])
            if offer["objective"] in {"completion_savings", "priced_completion"}:
                _require(isfinite(facts.pop("nominal_release_s")), "invalid nominal release")
            if "valuation" in facts:
                _require(facts.pop("valuation") == "before_quality_filter", "unknown valuation")
            if "floor" in facts:
                _record(facts, "floor")
                _record(facts["floor"], "law scope method exact lower upper work max_work")
            elif "evidence" in facts:
                _record(facts, "evidence")
            elif "law" in facts:
                _record(
                    facts,
                    "law payoff separate_cost follow_ns",
                    "by_class n_min n_max history history_n sample_weight sample_fallback_s",
                )
                if "history" in facts:
                    _record(facts["history"], "n kappa sample_weight payoff fallback_s")
            else:
                _record(
                    facts,
                    "pi source theta mu_fixed tp_before_competition fp_before_competition",
                    "ranked",
                )
                if "ranked" in facts:
                    _record(
                        facts["ranked"],
                        "law method exact lower upper work max_work events raw_events",
                    )


def _stats(s):
    _record(
        s,
        "scope issuance backup source catalog pricing query n access pilot_signal map anchors calls "
        "quotes excluded omitted failures pending held_ns frozen_after_wave unsettled "
        "planning_ns purpose_ns total_cpu_ns",
        "history",
    )
    _record(s["backup"], "initial released_at final_ns")
    _record(s["issuance"], "status reserve_ns")
    source = s["source"]
    if source.get("backend") == "SyntheticEndpoint":
        _record(source, "backend surface_version clock charge_ratio")
    if source.get("backend") == "CalBackend":
        _record(source, "backend surface_version clock snapshot")
    _require(type(s["map"]) is list, "MAP log")
    for fit in s["map"]:
        _record(fit, "bucket tier n exec theta interior")
    access = s["access"]
    _require(type(access) is dict, "access record")
    if access:
        _record(
            access,
            "chosen requested loo_sse directions prior_weight signal tiers off_support",
            "paid_buckets",
        )
        for row in access["directions"].values():
            _record(row, "sign rho n")


def _restore(body, job):
    _record(
        body,
        "status valid spent_ns quality covered returned audit stats waves routes events frozen",
    )
    _record(body["frozen"], " ".join(f.name for f in fields(Frozen)))
    _require(
        all(type(body[k]) is tuple for k in ("waves", "routes", "events", "returned")),
        "trace tuple structure",
    )
    _stats(body["stats"])
    # Preserve number types in the query even where Python regards True == 1.
    _require(_json(_encode(body["stats"]["query"])) == _json(_encode(asdict(job))), "wrong query")
    for w in body["waves"]:
        _wave(w)
    for record in body["routes"]:
        _route(record)
    # The only two record classes accepted here are fixed imports. Never use
    # the document to select a callable, an import path or a serializer.
    result = Run(
        body["status"],
        Frozen(**body["frozen"]),
        body["audit"],
        body["spent_ns"],
        body["stats"],
        body["waves"],
        body["routes"],
        body["events"],
    )
    for key, value in (
        ("valid", result.valid),
        ("quality", result.frozen.quality),
        ("covered", result.frozen.covered),
        ("returned", result.returned),
    ):
        _require(
            _json(_encode(body[key])) == _json(_encode(value)), "inconsistent duplicated summary"
        )
    return result


def dump(job, bundle, cat, costs, result) -> dict:
    """Validate and detach a strict JSON document. No file is created."""
    check(job, bundle, cat, costs, result)
    body = result.to_dict(detail=True)
    _restore(body, job)
    doc = _encode({"schema": _SCHEMA, "inputs": _inputs(job, bundle, cat, costs), "run": body})
    return {**doc, "sha256": _hash(doc)}


def load_and_check(doc, job, bundle, cat, costs) -> Run:
    """Rebuild and independently check a dict, JSON string or UTF-8 bytes.

    Pass raw JSON at a file boundary: a normal dict parser may already have
    overwritten duplicate object keys before handing the data to this function.
    Strings are always JSON data, never filenames.
    """
    try:
        if type(doc) is bytes:
            doc = doc.decode("utf-8")
        if type(doc) is str:
            doc = json.loads(doc, object_pairs_hook=_pairs, parse_constant=_constant)
        parsed = _decode(doc)
        _record(parsed, "schema inputs run sha256")
        _require(parsed["schema"] == _SCHEMA, "unknown schema")
        _require(
            parsed["sha256"] == _hash({k: doc[k] for k in ("schema", "inputs", "run")}),
            "document checksum",
        )
        _require(
            _json(doc["inputs"]) == _json(_encode(_inputs(job, bundle, cat, costs))),
            "input binding",
        )
        result = _restore(parsed["run"], job)
        check(job, bundle, cat, costs, result)
        return result
    except (
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ) as exc:
        raise ValueError("invalid trace structure") from exc
