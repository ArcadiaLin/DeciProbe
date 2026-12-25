"""Named Main4 policies as executable root plans on a public CPU projection.

This module opens no observation store, evaluation code, or previous policy trace.
The only historical selections read by cal_choice are pinned *cal* lookup tables.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import cache
from hashlib import sha256
from math import inf, isclose, isfinite
from pathlib import Path
from time import process_time

import yaml

import system
from system.contracts import ActionSpec, ReplayBundle
from system.v2.api import make_policy
from system.v2.audit import audit_result
from system.v2.batching import BatchParams, beta_H, choose_wave_size
from system.v2.catalog import Catalog
from system.v2.config import mechanisms_from, params_from
from system.v2.contract import ACCOUNTS, QueryContract, ReferenceProtocol
from system.v2.controller import Engine, bucket_uncertainty
from system.v2.costs import CostModel, tier_batch_key
from system.v2.data import (
    FREE_FEATURES,
    PAID_FEATURES,
    WORKLOAD_TASKS,
    guard_sealed,
    paid_group_dependencies,
)
from system.v2.trace import RunResult

from ..runtime.ledger import cap, debit

ROOT = Path(system.__file__).resolve().parent.parent
MAIN4 = ROOT / "experiments/main4"
ARMS_HASH = "62a39ab9492dc92598f291964c160658e21b1f709b0a172d7ffb52a2ee2d747f"
TEMPLATE_HASH = "a6dbec80f87de02b81b661cd478589ec91d4b5e6f62461062dc315c7a86b1e5d"
DEFAULT_SEED = 20261211
MAIN = "main_optimizer"
PROBE = "probe_then_freeze_w3"
ADAPTIVE = "adaptive_"


def _pinned(path: Path, expected: str) -> bytes:
    guard_sealed(path, path.resolve())
    if path.resolve() != path:
        raise ValueError("unexpected metadata symlink")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Main4 metadata changed: {path.name}")
    return data


@cache
def _registry():
    # See experiments/main4/grid.py::config and validate_configs.py::resolve_arm.
    arms = yaml.safe_load(_pinned(MAIN4 / "configs/arms.yaml", ARMS_HASH))
    template = yaml.safe_load(_pinned(MAIN4 / "configs/single_query_template.yaml", TEMPLATE_HASH))
    spec = arms["deployable_baselines"]
    pool = tuple(arms["cal_selected_primary_baseline"]["candidate_pool"])
    if len(pool) != 13 or spec[PROBE]["inherits"] != MAIN:
        raise ValueError("unsupported frozen policy menu")
    base = {k: template[k] for k in ("mechanisms", "params")}
    catalog = {a: base | spec[a] for a in pool}
    catalog.update({ADAPTIVE + a: catalog[a] for a in pool})
    catalog[MAIN] = arms[MAIN]
    catalog[PROBE] = arms[MAIN] | {"strategy": spec[PROBE]["strategy"]}
    return catalog


def names() -> tuple[str, ...]:
    """A pool, B pool, original V2, then three-wave probe and freeze."""
    return tuple(_registry())


def _spec(name):
    if not isinstance(name, str) or name not in _registry():
        raise ValueError("expected a registered strategy name, not a pool or cal selection")
    return _registry()[name]


def describe(name: str) -> dict:
    """Public properties for candidate generation. No model readouts are needed."""
    spec = _spec(name)
    strategy = spec["strategy"]["name"]
    args = spec["strategy"].get("args", {})
    adaptive = name.startswith(ADAPTIVE) or name in (MAIN, PROBE)
    if "tier" in args:
        tiers = (args["tier"],)
    elif "low" in args:
        tiers = (args["low"], args["high"])
    else:
        tiers = tuple(spec["mechanisms"]["tiers"])
    order = "lexical" if strategy == "fixed_lexical" else args.get("order", "adaptive")
    return {
        "name": name,
        "strategy": strategy,
        "order": order,
        "tiers": tiers,
        "adaptive_batch": adaptive,
        "widths": BatchParams().sizes if adaptive else (args["w"],),
        "upgrade": len(tiers) > 1,
        "target": args.get("target"),
        "freeze_after_waves": args.get("freeze_after_waves"),
    }


# Same class as experiments/main4/adaptive_pointwise.py. Copy only this
# class because importing the experiment runner would import evaluation code.
# validation/test_baselines.py checks the two class ASTs for equality.
class AdaptivePointwise:
    """Choose a prefix length only. The underlying policy retains queue semantics."""

    def __init__(self, base):
        self.base = base
        self.name = f"adaptive_{base.name}"
        # Every legal S0 is available in this clean snapshot. Proposing a longer
        # prefix never consumes evidence. The baseline advances on settlement.
        self.base.w = max(BatchParams().sizes)

    def propose(self, engine, rec):
        prop = self.base.propose(engine, rec)
        requests = prop.requests
        if not requests:
            return prop
        if set(engine.buckets) != {"all"} or any(r.action.kind != "S0" for r in requests):
            raise ValueError("expected a single pointwise queue")
        # Same scheduler inputs as OptimizerPolicy._execute, but only the
        # existing pointwise bucket and the baseline's own queue priorities.
        bucket = engine.buckets["all"]
        p = engine.P.batch
        pi = bucket.local_pi(engine.P.kappa_local)
        uncertain = bool(
            bucket.n_rem and bucket_uncertainty(bucket, engine.P.kappa) > p.uncertain_rel_sd
        )
        ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in requests[:2]), reverse=True)
        close = (
            len(ratios) == 2
            and ratios[0] > 0
            and (ratios[0] - ratios[1]) / ratios[0] < p.close_ratio
        )
        k = engine.contract.K
        returned = len(engine.store.returned())
        mu = engine.store.index.mu_K() if engine.m.mu else 0.0
        boundary = k != inf and (
            abs(mu - engine.last_mu) > 1e-12 or engine.last_returned_n < k <= returned
        )
        w, details = choose_wave_size(
            p,
            lambda size: engine.costs.call(requests[0].action, size),
            k,
            returned,
            pi,
            beta_H(p, uncertain, close, boundary),
            len(requests),
        )
        engine.last_mu, engine.last_returned_n = mu, returned
        prop.diag["batch"] = details | {
            "pi": pi,
            "available": len(requests),
            "uncertain": uncertain,
            "close": close,
            "boundary": boundary,
        }
        return replace(prop, requests=requests[:w], w=w)


def make(name: str, catalog: Catalog, contract: QueryContract, *, seed=DEFAULT_SEED):
    """As in V2 make_policy, always with a fresh policy object."""
    spec = _spec(name)
    if type(seed) is not int or seed < 0:
        raise ValueError("invalid policy seed")
    if contract.reference != ReferenceProtocol() or catalog.reference != asdict(contract.reference):
        raise ValueError("expected frozen Main4 reference")
    if not set(describe(name)["tiers"]) <= set(catalog.tiers):
        raise ValueError("required tier missing from catalog")
    strategy = spec["strategy"]
    policy, mech, params = make_policy(
        strategy["name"],
        strategy.get("args", {}),
        catalog,
        contract,
        mechanisms_from(spec["mechanisms"]),
        params_from(spec["params"] | {"seed": seed}),
    )
    if name.startswith(ADAPTIVE):
        if params.batch.adaptive or params.batch.fixed != 32 or mech.groups or mech.partition:
            raise ValueError("expected Main4 fixed-width pointwise parent")
        params = replace(params, batch=replace(params.batch, adaptive=True))
        policy = AdaptivePointwise(policy)
    return policy, mech, params


def _public(bundle, catalog, contract, costs, bucket_specs):
    """Validate the CPU projection before even simulating an opening."""
    if bundle.observations:
        raise ValueError("only public bundles with no observations are accepted")
    if contract.reference != ReferenceProtocol() or catalog.reference != asdict(contract.reference):
        raise ValueError("expected frozen Main4 reference")
    if contract.budgets.unit("exec") != "gpu_s":
        raise ValueError("Main4 pricing requires gpu_s")
    if costs.batch_key is not tier_batch_key or costs.reference_w != 32:
        raise ValueError("expected tier batching and reference width 32")
    p = dict(bundle.provenance)
    if p.get("split", "synthetic") not in ("cal", "synthetic"):
        raise ValueError("expected synthetic or authorized cal projection")
    if (
        p.get("split") == "cal"
        and not {"snapshot", "task", "models", "protocol", "surface", "catalog", "projection"}
        <= p.keys()
    ):
        raise ValueError("missing projection identity")
    if p.get("split") == "cal" and (catalog.version != catalog.digest() or costs.mode != "surface"):
        raise ValueError("changed calibration or missing surface")
    if p.get("protocol", contract.reference.protocol) != contract.reference.protocol:
        raise ValueError("wrong bundle protocol")
    if p.get("catalog", catalog.version) != catalog.version:
        raise ValueError("wrong catalog version")
    if p.get("surface", costs.version) != costs.version:
        raise ValueError("wrong tariff version")
    if "task" in p and p["task"] != catalog.task:
        raise ValueError("wrong bundle task")
    if catalog.task in WORKLOAD_TASKS and WORKLOAD_TASKS[catalog.task]["op"] != contract.op:
        raise ValueError("wrong query operator")
    catalog.validate_sources(
        task=catalog.task,
        snapshot_version=p.get("snapshot"),
        models=json.loads(p.get("models", "{}")),
        require_sources="snapshot" in p,
    )
    if (
        "snapshot" in p
        and catalog.notes.get("labels_used") != "none (reference model judgments only)"
    ):
        raise ValueError("expected reference-only calibration")
    if len(p) != len(bundle.provenance) or not bundle.candidates:
        raise ValueError("bad provenance or empty bundle")
    ids = {c.candidate_id for c in bundle.candidates}
    if len(ids) != len(bundle.candidates):
        raise ValueError("duplicate candidate")
    if bundle.calibration or bundle.bucket_specs:
        raise ValueError("do not attach legacy calibration or feature bindings")
    paid = set(PAID_FEATURES) | {k for k, v in bundle.feature_costs if v > 0}
    public_features = set(FREE_FEATURES) - paid
    has_bm25 = True
    for c in bundle.candidates:
        features = dict(c.features)
        if (
            c.prior is not None
            or len(features) != len(c.features)
            or not set(features) <= public_features
            or any(not isfinite(v) for v in features.values())
        ):
            raise ValueError("only public unlabelled features are permitted")
        has_bm25 &= "bm25" in features
    # The unfiltered Catalog can contain paid scheme cutpoints. No candidate
    # membership or private value may be exposed through those schemes.
    deps = {k: v["feature"] for k, v in catalog.bucket_specs.items()}
    for scheme, spec in (bucket_specs or {}).items():
        if deps.setdefault(scheme, spec["feature"]) != spec["feature"]:
            raise ValueError("inconsistent bucket feature mapping")
    for scheme, field in json.loads(p.get("bucket_features", "{}")).items():
        if deps.setdefault(scheme, field) != field:
            raise ValueError("inconsistent bucket feature mapping")
    keys = set()
    direct = set()
    for a in bundle.actions:
        if (
            not a.key
            or a.key in keys
            or a.tier not in catalog.tiers
            or not set(a.members) <= ids
            or len(set(a.members)) != len(a.members)
            or not costs.dispatchable(a)
            or not 0 < costs.call(a) < inf
        ):
            raise ValueError("illegal, duplicate or unpriced action")
        keys.add(a.key)
        if a.kind == "S0":
            if len(a.members) != 1 or (a.tier, a.members[0]) in direct:
                raise ValueError("duplicate or invalid S0")
            direct.add((a.tier, a.members[0]))
            continue
        parts = a.bucket.split("::")
        scheme = parts[1] if len(parts) > 1 else parts[0]
        if (
            a.kind not in ("S1", "S2")
            or a.k not in (4, 8)
            or not 2 <= len(a.members) <= a.k
            or paid_group_dependencies(a.bucket, paid, deps)
            or (scheme not in ("", "single", "all") and deps.get(scheme) not in public_features)
            or (p.get("split") == "cal" and a.bucket != f"{catalog.task}::single::all")
        ):
            raise ValueError("illegal or private group action")
    complete = {t for t in catalog.tiers if all((t, cid) in direct for cid in ids)}
    return complete, has_bm25


def eligible(
    bundle: ReplayBundle,
    catalog: Catalog,
    contract: QueryContract,
    costs: CostModel,
    *,
    bucket_specs=None,
) -> tuple[str, ...]:
    """Domain-level executability, independent of available funds and realized support."""
    complete, lexical = _public(bundle, catalog, contract, costs, bucket_specs)
    out = []
    for name in names():
        info = describe(name)
        if not set(info["tiers"]) <= complete or (info["order"] == "lexical" and not lexical):
            continue
        if info["target"] is not None and not catalog.signal.get(info["tiers"][0]):
            continue
        out.append(name)
    return tuple(out)


def _ns_limit(budgets):
    """Cap for the common portfolio scope. None means incomparable, inf unbounded."""
    if (
        budgets.part
        or budgets.audit
        or budgets.tune
        or any(budgets.unit(a) != "gpu_s" for a in ACCOUNTS)
        or any(len(set(p.accounts)) != len(p.accounts) for p in budgets.pools)
    ):
        return None
    return min([cap(budgets.exec), *(cap(p.cap) for p in budgets.pools if "exec" in p.accounts)])


def _quote_ns(actions, costs):
    """Match Board.prices and Ledger.reserve at charge ratio 1 on the FINAL wave."""
    widths = Counter(a.tier for a in actions)
    prices = {a.key: costs.call(a, widths[a.tier]) for a in actions}
    if len(prices) != len(actions) or not all(0 < p < inf for p in prices.values()):
        raise ValueError("ambiguous or unpriced final wave")
    return {key: debit(p) for key, p in prices.items()}


class _RejectedWave(Exception):
    pass


class _NsEngine(Engine):
    """Leave V2 planning intact. Reject an unpayable wave before ledger launch."""

    def run(self):
        self.spent_ns = 0
        self.limit_ns = _ns_limit(self.contract.budgets)
        start = process_time()
        try:
            return super().run()
        except _RejectedWave:
            return self.freeze(start)

    def _halt_ns(self, rec, reason):
        self.stop_reason = rec["stop"] = reason
        self.waves.append(rec)
        raise _RejectedWave

    def _execute(self, reqs, rec):
        if any(r.account != "exec" for r in reqs):
            raise ValueError("expected execution only")
        quotes = _quote_ns(tuple(r.action for r in reqs), self.costs)
        reserved = sum(quotes.values())
        room = self.limit_ns - self.spent_ns
        rec["reserve_ns"] = reserved
        if reserved > room:
            # _reserve already inserted "new" entries. No call has launched.
            # freeze() releases any remaining commitments and records unverified items.
            for r in reqs:
                self.ledger.release(r.action.key)
            rec["refused_ns"] = {"keys": list(quotes), "room_ns": room, "required_ns": reserved}
            self._halt_ns(rec, "NS_CAP_REJECTED")
        super()._execute(reqs, rec)
        paid = {row["key"]: debit(row["charge"]) for row in rec["results"]}
        rec["charged_ns"] = sum(paid.values())
        self.spent_ns += rec["charged_ns"]
        if any(amount > quotes[key] for key, amount in paid.items()):
            self._halt_ns(rec, "PRICE_BREACH")
        if paid != quotes:
            self._halt_ns(rec, "TARIFF_MISMATCH")
        if self.executor.backend.failure:
            self._halt_ns(rec, self.executor.backend.failure)


def _ns_summary(result, paid, bundle, budgets, costs, enforce_ns):
    """Independently reprice the V2 trace and sum every receipt, including failures."""
    limit = _ns_limit(budgets)
    if limit is None:
        return {
            "ok": False,
            "reason": "OUTSIDE_NS_SCOPE",
            "enforced": False,
            "calls": len(paid),
            "spent_ns": None,
            "accounts_ns": None,
            "limit_ns": None,
        }
    specs = {a.key: a for a in bundle.actions}
    charges = {r.key: debit(r.card_seconds) for r in paid}
    seen, breach, mismatch = set(), False, False
    for wave in result.waves:
        requests = wave.get("requests", ())
        quotes = _quote_ns(tuple(specs[r["key"]] for r in requests), costs)
        actual = {row["key"]: debit(row["charge"]) for row in wave.get("results", ())}
        if (
            actual.keys() != quotes.keys()
            or seen.intersection(actual)
            or any(r["account"] != "exec" for r in requests)
            or any(charges.get(key) != fee for key, fee in actual.items())
        ):
            raise ValueError("unreconciled ns settlement")
        seen.update(actual)
        breach |= any(amount > quotes[key] for key, amount in actual.items())
        mismatch |= actual != quotes
    if len(paid) != len(charges) or seen != charges.keys():
        raise ValueError("incomplete ns audit")
    spent = sum(charges.values())
    reason = None
    if result.stop_reason == "NS_CAP_REJECTED":
        reason = result.stop_reason
    elif breach:
        reason = "PRICE_BREACH"
    elif mismatch:
        reason = "TARIFF_MISMATCH"
    elif spent > limit:
        reason = "NS_CAP_EXCEEDED"
    return {
        "ok": reason is None,
        "reason": reason,
        "enforced": enforce_ns,
        "calls": len(paid),
        "spent_ns": spent,
        "accounts_ns": dict.fromkeys(ACCOUNTS, 0) | {"exec": spent},
        "limit_ns": None if limit == inf else limit,
    }


def _engine(name, bundle, catalog, contract, backend, costs, seed, bucket_specs, enforce_ns):
    if type(enforce_ns) is not bool or (enforce_ns and _ns_limit(contract.budgets) is None):
        raise ValueError("ns enforcement requires the execution-only gpu_s portfolio contract")
    if name not in eligible(bundle, catalog, contract, costs, bucket_specs=bucket_specs):
        raise ValueError("unavailable strategy for this projection")
    policy, mech, params = make(name, catalog, contract, seed=seed)
    cls = _NsEngine if enforce_ns else Engine
    return cls(
        contract,
        catalog,
        bundle,
        backend,
        policy=policy,
        mechanisms=mech,
        params=params,
        cost_model=costs,
        bucket_specs=bucket_specs,
        provenance=dict(bundle.provenance)
        | {
            "round6_baseline": name,
            "scope": "query_projection",
            "round6_enforce_ns": enforce_ns,
            "arms_sha256": ARMS_HASH,
            "template_sha256": TEMPLATE_HASH,
        },
    )


class _Opening(Exception):
    pass


class _Intercept:
    def execute(self, actions):
        raise _Opening(actions)


def opening(
    name: str,
    bundle: ReplayBundle,
    catalog: Catalog,
    contract: QueryContract,
    costs: CostModel,
    *,
    seed=DEFAULT_SEED,
    bucket_specs=None,
    enforce_ns=False,
) -> tuple[ActionSpec, ...]:
    """First batch after V2 reservation, stopped immediately before backend access."""
    engine = _engine(
        name, bundle, catalog, contract, _Intercept(), costs, seed, bucket_specs, enforce_ns
    )
    try:
        engine.run()
    except _Opening as first:
        return first.args[0]
    return ()


class _Dispatch:
    """Only actual requests produce a receipt. Keep just those for independent auditing."""

    def __init__(self, backend, enforce_ns, success):
        self._backend = backend
        self._strict = enforce_ns
        self._success = success
        self.failure = None
        self.paid = []

    def execute(self, actions):
        reads = tuple(self._backend.execute(actions))
        if tuple(r.key for r in reads) != tuple(a.key for a in actions):
            raise ValueError("missing, reordered or unrequested observation")
        if any(r.card_seconds is None or not 0 <= r.card_seconds < inf for r in reads):
            raise ValueError("unsettled backend observation")
        if self._strict:
            # V2 uses the invalid flag, while the common contract also treats
            # an overflow as a paid unresolved response.
            reads = tuple(
                replace(r, invalid=True, error=r.error or "overflow") if r.overflow else r
                for r in reads
            )
        for action, read in zip(actions, reads, strict=True):
            p = read.probabilities
            if read.invalid:
                if action.kind == "S0" and action.tier in self._success:
                    self.failure = "SUCCESS_BREACH"
                elif (read.error or "").startswith("SUPPORT_FAILURE"):
                    self.failure = "SUPPORT_FAILURE"
                continue
            arity = 2 + len(action.members) if action.kind == "S2" else 2
            if (
                len(p) != arity
                or not all(0 <= v <= 1 for v in p)
                or not isclose(sum(p), 1.0, abs_tol=1e-6)
            ):
                raise ValueError("malformed receipt")
        self.paid.extend(reads)
        return reads


def run(
    name: str,
    bundle: ReplayBundle,
    catalog: Catalog,
    contract: QueryContract,
    backend,
    costs: CostModel,
    *,
    seed=DEFAULT_SEED,
    bucket_specs=None,
    enforce_ns=False,
    success=(),
) -> RunResult:
    """Commit to one named policy and one fresh single-use backend, then audit the frozen trace."""
    if (
        type(success) is not tuple
        or not set(success) <= set(catalog.tiers)
        or (success and not enforce_ns)
    ):
        raise ValueError("success guarantees require the common contract and known tiers")
    dispatch = _Dispatch(backend, enforce_ns, success)
    engine = _engine(
        name, bundle, catalog, contract, dispatch, costs, seed, bucket_specs, enforce_ns
    )
    if not callable(getattr(backend, "claim", None)) or not callable(
        getattr(backend, "execute", None)
    ):
        raise TypeError("backend must support claim() and execute(actions)")
    if hasattr(backend, "surface") and costs.surface is not backend.surface:
        raise ValueError("backend and predictor bound to different surfaces")
    if backend.claim() is False:
        raise PermissionError("backend rejected query")
    result = engine.run()
    result.provenance["round6_success"] = success
    result.stats["round6_invalid"] = {
        x.key: x.error or "invalid" for x in dispatch.paid if x.invalid or not x.probabilities
    }
    result.stats["round6_ns"] = _ns_summary(
        result, dispatch.paid, bundle, contract.budgets, costs, enforce_ns
    )
    if callable(getattr(backend, "provenance", None)):
        result.provenance["backend_provenance"] = dict(backend.provenance())
    report = audit_result(result.to_json(), replace(bundle, observations=tuple(dispatch.paid)))
    result.stats["round6_audit"] = asdict(report)
    if not report.ok:
        raise ValueError(f"V2 trace audit failed: {report.failures[:3]}")
    return result


def valid_for_portfolio(result: RunResult, success=()) -> bool:
    """Common best-effort eligibility. A paid failed scan alone is not a verification debt."""
    ns = result.stats["round6_ns"]
    if (
        not ns["ok"]
        or not ns["enforced"]
        or not result.stats["round6_audit"]["ok"]
        or result.overruns
        or result.unfulfilled
        or result.stop_reason in {"SUCCESS_BREACH", "SUPPORT_FAILURE"}
    ):
        return False
    invalid = result.stats["round6_invalid"]
    if any(reason.startswith("SUPPORT_FAILURE") for reason in invalid.values()):
        return False
    guaranteed = set(success) | set(result.provenance["round6_success"])
    ordinary = set()
    for wave in result.waves:
        for r in wave.get("requests", ()):
            if r["kind"] == "S0" and r["key"] in invalid:
                if r["purpose"] == "verify" or r["tier"] in guaranteed:
                    return False
                ordinary.add((r["members"][0], f"invalid_readout:{r['key']}"))
    return all(item in ordinary for item in result.unverified.items())


@dataclass(frozen=True)
class CalChoice:
    """A frozen cell selection, never a selector for a projected or retuned query."""

    arm: str
    task: str
    mult: float
    limit: int | None
    objective: str
    name: str
    identity: str
    scope: str = "whole_main4_cal_cell_only"


# Only read cal selectors. Restrict paths and file identities before opening any data.
_SELECTION_HASH = {
    ("A", "U_bal"): "c400fe2b7f44f67c47c453eb3ad987fac3497f97a085e4663722555583ba32ad",
    ("A", "U_hp"): "e17268dd4da31121e4d5e6863940b31490007ae939bac5fd23259db8719d7faf",
    ("A", "U_hr"): "a4cbe5ad1e7194f5da056eb9b0647b6e261487d60e25e79660ce5965851218b6",
    ("A", "U_htp"): "105376d88f761d3d64289207ad65a615a30f1b82ae373a683c1a080c30d61447",
    ("B", "U_bal"): "dc227a80755e6a6a9fb6497c93c3158cbdf4251b6c23dec41fa7b46b7f724096",
}


def cal_choice(arm: str, task: str, mult: float, limit: int | None, objective="U_bal") -> CalChoice:
    """Metadata lookup only. No execution via pool aliases or extrapolation to other objectives."""
    key = arm, objective
    if (
        key not in _SELECTION_HASH
        or task not in WORKLOAD_TASKS
        or type(mult) not in (int, float)
        or mult not in (0.15, 0.3, 0.6, 1.0, 2.0, 3.5)
        or limit is not None
        and (type(limit) is not int or limit not in (10, 100))
    ):
        raise ValueError("outside the frozen Main4 cal selection grid")
    base = ROOT / "runs/main4"
    if objective == "U_bal":
        path = base / f"portable-a-v1/bundle/metadata/selection-{arm}.json"
    else:
        path = base / f"replay-a-v2/selection-{objective}.json"
    doc = json.loads(_pinned(path, _SELECTION_HASH[key]))
    choice = doc["choices"][f"{objective}/primary_wave_surface/{task}/b{float(mult)}_k{limit}"]
    name = choice["candidate_pool"] if arm == "A" else choice
    if name not in names()[:26] or name.startswith(ADAPTIVE) != (arm == "B"):
        raise ValueError("outside the pointwise pool")
    return CalChoice(arm, task, float(mult), limit, objective, name, doc["identity"])
