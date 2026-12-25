"""Trusted CPU host. The planner sees a projection, never the target response provider."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from hashlib import sha256
from time import perf_counter_ns

from system.v2.costs import CostModel

from .adapters import baselines, portable
from .adapters.synthetic import Endpoint, SyntheticView, make_domain, response
from .contracts.config import controls, parse_job, wire
from .contracts.quality import meets
from .contracts.query import Job
from .examples import synthetic_world
from .operators.board import comparable_menu
from .optimizer.library import library
from .optimizer.portfolio import Strategy, ViewOffer, _check_strategy, compare, dispatch
from .optimizer.universal import certify
from .runtime.check import check
from .runtime.ledger import Ledger, debit
from .runtime.session import preview, run
from .statistics.panels import catalog_world


@dataclass(frozen=True)
class Inputs:
    job: Job
    bundle: object
    cat: object
    costs: CostModel
    backend: object
    view: object = None

    @property
    def public(self):
        return (self.bundle, self.cat, self.costs)

    @property
    def offer(self):
        return ViewOffer(self.view.identity, self.view.cost) if self.view else None

    def opening(self, plan, job):
        if plan.controls is not None:
            return preview(job, *self.public, view_offer=self.offer)
        _check_strategy(job, plan)
        acts = baselines.opening(
            plan.name,
            comparable_menu(job, *self.public),
            self.cat,
            job.q,
            self.costs,
            seed=job.controls.seed,
            bucket_specs=_specs(self.cat),
            enforce_ns=True,
        )
        prices = self.costs.wave(acts)
        return {
            "status": "READY" if acts else "NO_OPENING",
            "opening": {
                "keys": tuple(a.key for a in acts),
                "reserve_ns": Ledger(job).reserve(prices.values()),
            }
            if acts
            else None,
        }

    def outcomes(self, params):
        """The execution provider is never used to construct model worlds."""
        worlds = []
        for spec in params:
            row = dict(spec)
            if "coupling" in row:
                world = catalog_world(self.bundle, self.cat, **row)
            else:
                world = synthetic_world(self.bundle, **row)
            if self.view:
                ids = [i.candidate_id for i in self.bundle.candidates]
                world = replace(
                    world, view=SyntheticView(row["seed"], self.view.cost).purchase(ids)
                )
            worlds.append(world)
        return worlds

    def select(self, doc):
        job = self.job
        params = dict(doc)
        panel = self.outcomes(params.pop("scenarios"))
        overrides = params.pop("variants", {})
        specific = params.pop("plans", None)
        generated = library(
            job,
            *self.public,
            allow_view=self.view is not None,
            include_frozen=params.pop("include_frozen", True),
            quality_scope=params.get("quality_scope", "hard"),
        )
        by_name = {s.name: s for s in generated}
        for name, args in overrides.items():
            if name in by_name:
                raise ValueError("duplicate plan name")
            by_name[name] = Strategy(name, controls(args, base=job.controls))
        plans = (
            tuple(by_name[k] for k in specific) if specific is not None else tuple(by_name.values())
        )
        if "probabilities" in params:
            params["probabilities"] = tuple(Fraction(str(x)) for x in params["probabilities"])
        allowed = {
            "mode",
            "quality_scope",
            "baseline",
            "max_paths",
            "max_states",
            "adapt",
            "probabilities",
        }
        if set(params) - allowed:
            raise ValueError("unknown risk fields")
        return compare(job, *self.public, plans, panel, view_offer=self.offer, **params)


def _specs(cat):
    return {
        k: v for k, v in cat.bucket_specs.items() if v["feature"] in ("bm25", "keyword_overlap")
    }


def inputs(doc):
    """Construct the target separately from the public menu. No default real source."""
    extra = set(doc) - {
        "source",
        "query",
        "contract",
        "controls",
        "guarantees",
        "strategy",
        "risk",
        "unrestricted",
    }
    if extra:
        raise ValueError(f"unknown input fields {sorted(extra)}")
    if type(doc.get("source", {})) is not dict:
        raise ValueError("source must be an object")
    raw = dict(doc.get("source", {}))
    kind = raw.pop("kind", "synthetic")
    if kind == "synthetic":
        seed = raw.pop("seed", 3)
        read = response(seed, drift=raw.pop("drift", False), reverse=raw.pop("reverse", False))
        multiplier = raw.pop("ratio", 1.0)
        if "view_cost" in raw and type(raw["view_cost"]) not in (int, float):
            raise ValueError("expected numeric view cost")
        view = SyntheticView(seed, raw.pop("view_cost")) if "view_cost" in raw else None
        if set(raw) - {"n", "groups"}:
            raise ValueError("unexpected synthetic input")
        b, cat, costs = make_domain(**raw)
        return Inputs(parse_job(doc), b, cat, costs, Endpoint(costs, read, ratio=multiplier), view)
    if kind != "cal":
        raise ValueError("expected synthetic or cal")
    task = raw.pop("task")
    if "first_group" in raw:
        group, ids = portable.first_group(task, raw.pop("first_group"))
        gids = (group,)
    elif "first_n" in raw:
        ids = portable.first_cids(task, raw.pop("first_n"))
        gids = ()
    else:
        ids = raw.pop("cids")
        gids = raw.pop("gids", ())
    if raw:
        raise ValueError("ambiguous or unsupported cal projection")
    s = portable.open_cal(task, ids, gids=gids)
    return Inputs(parse_job(doc, op=s.op), s.bundle, s.catalog, CostModel(s.surface), s.backend)


def _summary(result, job, host, detail):
    check(job, *host.public, result)
    actions = {a.key: a for a in host.bundle.actions}
    counts = Counter()
    for w in result.waves:
        for key in w.get("keys", ()):
            a = actions[key]
            counts[w["phase"], a.kind, a.tier] += 1
    short = result.to_dict()
    if not detail:
        if "history" in result.stats:
            short["history"] = result.stats["history"]
        short.pop("returned")
        stats = short.pop("stats")
        short.update(
            {
                key: stats[key]
                for key in (
                    "calls",
                    "issuance",
                    "quotes",
                    "planning_ns",
                    "total_cpu_ns",
                    "purpose_ns",
                    "excluded",
                    "pending",
                    "unsettled",
                    "failures",
                    "held_ns",
                    "access",
                    "anchors",
                    "frozen_after_wave",
                )
            }
        )
        short["map_fits"] = len(stats["map"])
        short["result_count"] = len(result.returned)
        short["first_route"] = result.routes[0] if result.routes else None
        short["last_route"] = result.routes[-1] if len(result.routes) > 1 else None
    else:
        short = result.to_dict(detail=True)
    return short | {
        "physical_calls": {"/".join(k): v for k, v in sorted(counts.items())},
        "wave_count": len(result.waves),
        "trace_check": "passed",
    }


def _verdict(request, scope, record):
    """Report the original quality clause separately from the execution program."""
    q = request.q
    if not q.has_floor:
        path = "not_requested"
    elif not record["valid"]:
        path = "invalid_execution"
    elif "quality" not in record:
        path = "not_checked"
    elif meets(q, record["quality"]):
        path = "proved"
    else:
        key, threshold = (
            ("paired", -q.epsilon_ref)
            if q.epsilon_ref is not None
            else ("utility", q.utility_floor)
        )
        path = "refuted" if record["quality"][key][1] < threshold else "undetermined"
    return {
        "quality_scope": scope if q.has_floor else "none",
        "compiled_execution_valid": record["valid"],
        "issuance_required": request.contract.require_audit,
        "issuance_status": record.get("audit", {}).get("status", "DISABLED"),
        "requested_floor_on_frozen_path": path,
    }


def _canonical(value):
    """Compare wire types as well as values, including true vs 1."""
    return json.dumps(
        wire(value), allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _host_digest(doc):
    """Bind the original source and request to one completed native trace.

    This detects inconsistent copies. It cannot authenticate a provider.
    Keep target settings outside the planner and hypothetical comparison.
    """
    binding = {
        "schema": "deciprobe.round6.host.v1",
        "trace_sha256": doc["trace"]["sha256"],
        "detail": "waves" in doc["result"],
        "source": doc["source"],
        "job": doc["job"],
        "strategy": doc["strategy"],
        "selected": doc["selected"],
        "target_reads": doc["target_reads"],
        "host_wall_ns_before_trace_check": doc["host_wall_ns_before_trace_check"],
    }
    if doc["strategy"] == "menu":
        binding["risk_request"] = doc["risk_request"]
        binding["simulation_cpu_ns"] = doc["portfolio"]["simulation_cpu_ns"]
    if doc["strategy"] in ("certified", "auto"):
        binding["unrestricted"] = doc["unrestricted"]
    return sha256(_canonical(binding)).hexdigest()


def _check_envelope(doc):
    """Check source consistency before opening any public projection."""
    if type(doc) is not dict or type(doc.get("strategy")) is not str:
        raise ValueError("expected a native host report")
    strategy = doc["strategy"]
    fields = {
        "source",
        "job",
        "strategy",
        "selected",
        "scope",
        "catalog",
        "pricing",
        "candidates",
        "actions",
        "target_reads",
        "status",
        "acceptance",
        "result",
        "host_wall_ns_before_trace_check",
        "trace",
        "host_sha256",
    }
    records = {"job", "source", "trace", "result", "acceptance", "scope"}
    if strategy == "menu":
        fields.update(("portfolio", "risk_request"))
        records.update(("portfolio", "risk_request"))
    elif strategy in ("auto", "certified"):
        fields.update(("proof", "unrestricted"))
        records.add("proof")
        if type(doc.get("unrestricted")) is not bool:
            raise ValueError("invalid reference proof scope")
    elif strategy != "route":
        raise ValueError("unsupported native trace strategy")
    if doc.keys() != fields or any(type(doc[k]) is not dict for k in records):
        raise ValueError("missing, unknown or malformed host report fields")
    if type(doc["trace"].get("sha256")) is not str:
        raise ValueError("missing trace checksum")
    counts = [
        doc[k] for k in ("target_reads", "candidates", "actions", "host_wall_ns_before_trace_check")
    ]
    if strategy == "menu":
        counts.append(doc["portfolio"].get("simulation_cpu_ns"))
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError("invalid host count or timer")
    if doc["host_sha256"] != _host_digest(doc):
        raise ValueError("source, model selection or trace binding mismatch")


def _check_provider(host, result):
    """Use only the provider declaration and paid bill. Never fetch a response."""
    if _canonical(result.stats["source"]) != _canonical(dict(host.backend.provenance())):
        raise ValueError("execution backend provenance differs from source")
    for wave in result.waves:
        if wave["phase"] == "materialize":
            offer = host.offer
            if (
                offer is None
                or offer.identity != wave["id"]
                or debit(offer.cost) != wave["charged_ns"]
            ):
                raise ValueError("materialization differs from the declared view offer")


def _allow_fallback(strategy, unrestricted, status):
    return (
        strategy == "auto"
        and not unrestricted
        and status
        not in {"POSITIVE_FLOOR_NEEDS_LAW", "INFEASIBLE_UTILITY_CEILING", "INFEASIBLE_COUNT"}
    )


def query(doc, *, execute=False, detail=False, trace=False):
    """Plan with no target reads or run exactly one selected policy. Never run a sweep."""
    start = perf_counter_ns()
    if trace and not execute:
        raise ValueError("a trace needs one execution")
    host = inputs(doc)
    request = job = host.job
    strategy = doc.get("strategy", "menu" if "risk" in doc else "route")
    report = {
        "strategy": strategy,
        "job": asdict(request),
        "source": deepcopy(doc.get("source", {"kind": "synthetic"})),
        "scope": dict(host.bundle.provenance),
        "catalog": host.cat.version,
        "pricing": host.costs.version,
        "actions": len(host.bundle.actions),
        "candidates": len(host.bundle.candidates),
    }
    if (strategy == "menu") != ("risk" in doc):
        raise ValueError("a risk declaration and the menu selector belong together")
    if "unrestricted" in doc and strategy not in ("certified", "auto"):
        raise ValueError("unrestricted hypotheses require the prior-free check")
    if type(doc.get("unrestricted", False)) is not bool:
        raise ValueError("unrestricted must be a boolean")
    decision = None
    if strategy in {"auto", "certified"}:
        proof = certify(request, *host.public, unrestricted=doc.get("unrestricted", False))
        report["proof"] = proof.to_dict()
        if proof.compiled:
            job = proof.compiled
            plan = Strategy("certified", job.controls)
        elif not _allow_fallback(strategy, doc.get("unrestricted", False), proof.status):
            return report | {"status": proof.status, "target_reads": 0}
        else:
            plan = Strategy("route", job.controls)
    elif strategy == "menu":
        decision = host.select(doc["risk"])
        report["portfolio"] = decision.to_dict()
        report["risk_request"] = deepcopy(doc["risk"])
        plan = decision.selected
        if not plan:
            return report | {"status": decision.status, "target_reads": 0}
        job = decision.execution_job
    elif strategy == "route":
        plan = Strategy("route", job.controls)
    else:
        plan = Strategy(strategy)
        _check_strategy(job, plan)
    report["selected"] = plan.name
    if not execute:
        proposal = host.opening(plan, job)
        if host.backend.used or (host.view and host.view.used):
            raise PermissionError("planning tried to use the target")
        return report | {"status": proposal["status"], "proposal": proposal, "target_reads": 0}
    if trace and plan.controls is None:
        raise ValueError("frozen policies use the native V2 trace with --detail")
    if decision is not None:
        result = dispatch(decision, *host.public, host.backend, view=host.view)
    elif plan.controls is None:
        result = baselines.run(
            plan.name,
            comparable_menu(job, *host.public),
            host.cat,
            job.q,
            host.backend,
            host.costs,
            seed=job.controls.seed,
            bucket_specs=_specs(host.cat),
            enforce_ns=True,
            success=job.guarantees.success,
        )
    else:
        result = run(job, *host.public, host.backend, view=host.view)
    wall = perf_counter_ns() - start
    if plan.controls is not None:
        record = _summary(result, job, host, detail)
        if trace:
            from .runtime.trace_io import dump

            _check_provider(host, result)
            report["trace"] = dump(job, *host.public, result)
    else:
        record = {
            "status": result.stop_reason,
            "valid": baselines.valid_for_portfolio(result),
            "accounting": result.stats["round6_ns"],
            "trace_check": result.stats["round6_audit"],
            "unfulfilled": result.unfulfilled,
            "unverified": result.unverified,
            "result_count": len(result.returned),
        }
        if detail:
            record["native"] = result.to_json()
    report |= {
        "status": record["status"],
        "result": record,
        "acceptance": _verdict(request, decision.quality_scope if decision else "hard", record),
        "target_reads": len(host.backend.used),
        "host_wall_ns_before_trace_check": wall,
    }
    if trace:
        if strategy in ("auto", "certified"):
            report["unrestricted"] = doc.get("unrestricted", False)
        report["host_sha256"] = _host_digest(report)
    return report


def verify_document(doc):
    """Recreate the public projection and recheck a saved native run. No target execution."""
    from .runtime.trace_io import load_and_check

    _check_envelope(doc)
    request = doc["job"]
    req = dict(request["contract"])
    host = inputs(
        {
            "source": doc["source"],
            "query": req.pop("query"),
            "contract": req,
            "controls": request["controls"],
            "guarantees": request["guarantees"],
        }
    )
    original = host.job
    if _canonical(request) != _canonical(asdict(original)):
        raise ValueError("inconsistent original query")
    scope = "hard"
    if doc["strategy"] in {"auto", "certified"}:
        proof = certify(host.job, *host.public, unrestricted=doc["unrestricted"])
        if _canonical(doc["proof"]) != _canonical(proof.to_dict()):
            raise ValueError("derived reference request mismatch")
        if proof.compiled:
            host = replace(host, job=proof.compiled)
        elif not _allow_fallback(doc["strategy"], doc["unrestricted"], proof.status):
            raise ValueError("this reference proof cannot authorize execution")
        if doc["selected"] != ("certified" if proof.compiled else "route"):
            raise ValueError("derived reference selection mismatch")
    elif doc["strategy"] == "menu":
        choice = doc["portfolio"]
        # Recompute only the declared hypothetical panel. Actual paid
        # decisions and the target provider play no role in this comparison.
        rebuilt_choice = host.select(doc["risk_request"])
        rebuilt = rebuilt_choice.to_dict()

        def without_timer(value):
            return {k: v for k, v in value.items() if k != "simulation_cpu_ns"}

        if _canonical(without_timer(choice)) != _canonical(without_timer(rebuilt)):
            raise ValueError("risk comparison differs from declared model selection")
        if (
            _canonical(choice["request"]) != _canonical(request)
            or doc["selected"] != choice["selection"]["name"]
        ):
            raise ValueError("derived menu request mismatch")
        scope = choice["quality_scope"]
        if doc["risk_request"].get("quality_scope", "hard") != scope:
            raise ValueError("different quality scope")
        # The selected program may strengthen the coverage clause as well as controls.
        host = replace(host, job=rebuilt_choice.execution_job)
        if _canonical(asdict(host.job)) != _canonical(choice["selected_program"]):
            raise ValueError("derived program mismatch")
    elif doc["strategy"] != "route" or doc["selected"] != "route":
        raise ValueError("unsupported native trace strategy")
    result = load_and_check(doc["trace"], host.job, *host.public)
    _check_provider(host, result)
    # Cross-check the visible summary against the validated trace. Never
    # reinterpret a model-only acceptance as a pathwise result certificate.
    data = doc["result"]
    expected = _summary(result, host.job, host, "waves" in data)
    if _canonical(doc["acceptance"]) != _canonical(_verdict(original, scope, expected)):
        raise ValueError("acceptance summary differs from execution")
    if _canonical(data) != _canonical(expected) or doc["status"] != result.status:
        raise ValueError("summary differs from the verified result")
    if (
        _canonical(doc["scope"]) != _canonical(dict(host.bundle.provenance))
        or doc["catalog"] != host.cat.version
        or doc["pricing"] != host.costs.version
        or doc["candidates"] != len(host.bundle.candidates)
        or doc["actions"] != len(host.bundle.actions)
    ):
        raise ValueError("outer input binding mismatch")
    paid = sum(len(w["keys"]) for w in result.waves if "receipts" in w)
    if not paid <= doc["target_reads"] <= result.stats["calls"]:
        raise ValueError("outer call count mismatch")
    return {
        "status": result.status,
        "trace_check": "passed",
        "valid": result.valid,
        "acceptance": doc["acceptance"],
        "selection_verified": doc["strategy"] in {"menu", "certified", "auto"},
        "target_reads": len(host.backend.used),
    }
