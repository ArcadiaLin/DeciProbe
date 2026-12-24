"""Join contract plans bound to the existing V2 reservation and execution protocol."""

from __future__ import annotations

import time
from dataclasses import asdict, replace

from experiments import v3_slice1 as s1
from system.v2.controller import Proposal
from system.v2.layer2 import Request
from system.v2.policies import FixedTierPolicy
from system.v3.batching import ordered_batches
from system.v3.slot_routing import Mode, Router

BATCHES = ("B", "B64", "B_opt_batch")
FILL = {f"Fill/{low}_x{alpha}": (low, alpha) for low in (s1.LOW, "tdec_2b") for alpha in (1, 2)}
MODES = {
    "Ref/lexical": Mode(reference_lexical=True),
    "Route/frozen": Mode(),
    "Route/online": Mode(feedback=True),
    "Route/frozen_fill": Mode(stop_on_fill=True),
    "Route/online_fill": Mode(feedback=True, stop_on_fill=True),
}


def programs(k):
    names = [f"{b}/{s}" for b in BATCHES for s in s1.STRATEGIES]
    if k is not None:
        # Keep the five original programs that may continue after first fill, too.
        names += [
            f"Orig{b}/{s}"
            for b in ("B", "B64")
            for s, spec in s1.STRATEGIES.items()
            if spec["name"].endswith("cascade")
        ]
        names.extend(FILL)
    names.extend(n for n, m in MODES.items() if k is not None or not m.stop_on_fill)
    return names


def issue(prices, calls, purpose, name, rec, diag=None):
    rec["phase"] = purpose
    width = len(calls)
    return Proposal(
        [Request(a, purpose, predicted=prices(a, width), reason=name) for a in calls],
        width,
        diag=diag or {},
    )


class StopAtFill:
    def __init__(self, base):
        self.base, self.name = base, base.name

    def propose(self, engine, rec):
        k = engine.contract.limit
        if k is not None and len(engine.store.returned()) >= k:
            return Proposal(stop="quota_filled")
        return self.base.propose(engine, rec)


class PrefixPolicy(s1.OrderedPolicy):
    """Slice 1's exact fixed-order DP, executable up to any paid wave boundary."""

    def propose(self, engine, rec):
        if not self.queue and not self.exhausted:
            self._stage(engine)
        if not self.queue:
            return Proposal(stop="prefix_cap" if self.exhausted else "domain_exhausted")
        calls, purpose = self.queue.popleft()
        return issue(self.prices, calls, purpose, self.name, rec)


class RevealedPolicy:
    """Recompute the interleaved queue after each paid prefix, never a future band."""

    def __init__(self, base, prices):
        self.base, self.prices = base, prices
        self.name = "B_opt_batch_" + base.name

    def propose(self, engine, rec):
        proposal = self.base.propose(engine, rec)
        if not proposal.requests:
            return proposal
        first = proposal.requests[0]
        known = []
        for r in proposal.requests:
            if r.action.tier != first.action.tier:
                break
            known.append(r.action)
        plan = ordered_batches(known, self.prices, engine.ledger.available("exec"))
        if not plan.count:
            return Proposal(stop="prefix_cap")
        return issue(
            self.prices,
            known[: plan.widths[0]],
            first.purpose,
            self.name,
            rec,
            {"visible_prefix": len(known), "cuts": asdict(plan)},
        )


class FillThenVerify:
    """Lexical low tier to alpha K, then review uncertain leaders, refill on shortage."""

    def __init__(self, name, problem, prices):
        self.name, self.p, self.prices = name, problem, prices
        low, self.alpha = FILL[name]
        self.scan = FixedTierPolicy(low, order="lexical", stop_when_full=False)
        self.filling = True
        self.qualified = set()

    def propose(self, engine, rec):
        k, high = self.p.query.limit, self.p.query.reference.tier
        leaders = engine.store.returned()
        lows = [c for c in leaders if engine.store.items[c].best != high]
        if len(leaders) == k and not lows:
            return Proposal(stop="reference_saturated")
        room = engine.ledger.available("exec")
        for c in engine.touched_wave:
            prob = engine.store.items[c].p
            if prob is not None and self.p.gain(prob) >= 0:
                self.qualified.add(c)
            else:
                self.qualified.discard(c)
        gap = (self.alpha if self.filling else 1) * k - len(self.qualified)
        if gap > 0:
            ids = self.scan._next(engine, min(64, gap))
            calls = [engine.point[self.scan.tier, c] for c in ids]
            plan = ordered_batches(calls, self.prices, room)
            if plan.count:
                return issue(self.prices, calls[: plan.widths[0]], "scan", self.name, rec)
        self.filling = False
        lows.sort(key=lambda c: (abs(engine.store.items[c].p - self.p.threshold), c))
        calls = [engine.point[high, c] for c in lows[:64]]
        plan = ordered_batches(calls, self.prices, room)
        if not plan.count:
            return Proposal(stop="prefix_cap" if calls or gap > 0 else "domain_exhausted")
        return issue(self.prices, calls[: plan.widths[0]], "upgrade", self.name, rec)


class QuotaPolicy:
    """The router receives public features, the balance and paid S0 tuples only."""

    def __init__(self, name, problem, prices, model):
        self.name, self.p, self.prices, self.model = name, problem, prices, model
        self.router = None

    def propose(self, engine, rec):
        if engine.contract != self.p.query or engine.obligations:
            raise ValueError("wrong contract or pending work")
        if self.router is None:
            self.router = Router(
                self.p, self.model.inventory, self.prices, engine.perm_pos, MODES[self.name]
            )
        r = self.router
        if r.waiting is not None:
            receipts = []
            for a in r.waiting.calls:
                c = a.members[0]
                item = engine.store.items[c]
                raw, key, wave = item.ev[a.tier]
                if item.best != a.tier or key != a.key or wave != engine.wave - 1:
                    raise ValueError("missing paid direct receipt")
                signal = self.model.signal(c, a.tier, raw, self.p.query.reference)
                receipts.append((key, item.p, signal))
            r.settle(receipts)
        job, stop = r.propose(engine.ledger.available("exec"))
        diag = {
            "mu": r.slots.mu,
            "eligible": r.slots.eligible,
            "confirmed": r.slots.confirmed,
            "revised": r.revised,
        }
        if stop:
            return Proposal(stop=stop, diag=diag)
        diag.update(source=job.source, fee=job.charge, delta=job.delta, summed=job.summed)
        return issue(self.prices, job.calls, job.purpose, self.name, rec, diag)


def policy_for(name, problem, cfg, cat, prices, model):
    batch, source = name.split("/")
    if source in s1.STRATEGIES:
        strategy = batch.removeprefix("Orig")
        prior = "B64" if strategy == "B_opt_batch" else strategy
        base, mech, params = s1.policy_for(problem, cfg, f"{prior}/{source}", cat, prices, {})
        if strategy == "B_opt_batch":
            cls = RevealedPolicy if getattr(base, "interleave", False) else PrefixPolicy
            base = cls(base, prices)
        return (base if batch.startswith("Orig") else StopAtFill(base)), mech, params
    policy = (
        FillThenVerify(name, problem, prices)
        if name in FILL
        else QuotaPolicy(name, problem, prices, model)
    )
    mech = replace(
        s1.mechanisms_from(cfg["mechanisms"]),
        partition=False,
        schemes=("single",),
        tiers=cat.tiers,
        groups=(),
        calibration=False,
        exploration=False,
        direction=False,
        upgrades=True,
        probe_alpha=0,
        adaptive_init_tier=False,
        cascade_plans=False,
        mu=True,
        struct_exit=False,
    )
    params = replace(s1.params_from(cfg["params"]), reservation="cover_all", tail_guard=False)
    return policy, mech, params


def execute(data, public, problem, cat, prices, model, name, seed, *, paid_backend=None):
    start = time.monotonic()
    if public.bundle.observations or public.vault is not None or public.task != data.task:
        raise ValueError("need matching public menu")
    if name not in programs(problem.query.limit) or (
        problem.contract.evidence != "any_direct" and name not in MODES
    ):
        raise ValueError("incompatible strategy")
    source = name.split("/")[-1]
    arm = source if source in s1.STRATEGIES else s1.adaptive.POOL[0]
    cfg = s1.pilot.config(data.task, data.split, arm, seed)
    policy, mech, params = policy_for(name, problem, cfg, cat, prices, model)
    spec = cfg["backend"]
    if paid_backend is not None:
        if data is not public:
            raise ValueError("the prefix verifier must not have snapshot access")
        spec = spec | {"instance": paid_backend}
    backend, costs = s1.make_backend(spec, data)
    host = s1.Engine(
        problem.query,
        cat,
        public.bundle,
        backend,
        policy=policy,
        mechanisms=mech,
        params=params,
        cost_model=costs,
        bucket_specs=public.bucket_specs,
        provenance=dict(public.provenance)
        | {
            "strategy": name,
            "backend": "wave_surface",
            "backend_provenance": dict(backend.provenance()),
        },
    )
    result = host.run()
    returned = s1.freeze(
        problem,
        result.decisions,
        pending=bool(result.unfulfilled or result.unverified),
        failed=bool(result.overruns),
    )
    meta = {
        "name": name,
        "contract": asdict(problem.contract),
        "returned": list(returned),
        "stages": getattr(getattr(policy, "base", None), "stages", []),
        "wall": time.monotonic() - start,
    }
    return result.to_json() | {"v3": meta}
