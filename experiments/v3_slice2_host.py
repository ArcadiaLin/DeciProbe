"""V2 replay host adapter. Only public ranks, the balance and paid evidence go back."""

from __future__ import annotations

import time
from dataclasses import asdict, replace

from experiments.v3_slice1 import SEEDS, adaptive, pilot
from system.v2.api import make_backend
from system.v2.config import mechanisms_from, params_from
from system.v2.controller import Engine, Proposal
from system.v2.layer2 import Request
from system.v3.physical import freeze
from system.v3.stages import Prefix, Rolling, RollingStages, Stages


class Adapter:
    def __init__(self, name, problem, prices, program):
        self.name, self.problem, self.prices, self.program = name, problem, prices, program
        self.router = None
        self.diagnostics = {}

    def _start(self, engine):
        plan = self.program
        if isinstance(plan, Rolling):
            self.router = RollingStages(self.problem, plan, self.prices, engine.perm_pos)
            self.diagnostics["price"] = plan.price
            self.diagnostics["screen"] = asdict(plan.replacement)
            return
        rank = engine.perm_pos
        if isinstance(plan, Prefix) or plan.order == "lexical":
            bm = engine.proxy_values("bm25")
            seq = sorted(rank, key=lambda c: (-bm[c], rank[c]))
            rank = {c: i for i, c in enumerate(seq)}
        if isinstance(plan, Prefix):
            plan = plan.bind(self.problem, self.prices, rank)
        self.router = Stages(self.problem, plan, self.prices, rank)
        self.diagnostics.update(funding=asdict(plan.funding), capped=plan.capped)

    def propose(self, engine, rec):
        if engine.contract != self.problem.query:
            raise ValueError("different host contract")
        if engine.obligations:
            rec["phase"] = "verification"
            return Proposal()
        if self.router is None:
            self._start(engine)

        def paid(cid, low):
            item = engine.store.items[cid]
            if item.status == "closed":
                return None
            if (
                item.status != "judged"
                or item.best != low
                or low not in item.ev
                or item.inflight
                or item.p is None
            ):
                raise ValueError("upgrade attempted before paid low-tier decision")
            return item.p

        job = self.router.next(engine.ledger.available("exec"), paid)
        if not job:
            self.diagnostics.update(
                triggered=self.router.triggers,
                dropped=self.router.dropped,
                repacked=getattr(self.router, "repacked", False),
            )
            return Proposal(stop="conditional_stages_complete")
        rec["phase"] = job.purpose
        requests = []
        for a in job.calls:
            if engine.actions.get(a.key) != a:
                raise ValueError("unavailable original request")
            if job.purpose == "upgrade":
                c = a.members[0]
                decision = engine.store.items[c]
                if (
                    a.tier != self.problem.query.reference.tier
                    or decision.status != "judged"
                    or not decision.ev
                    or a.tier in decision.ev
                ):
                    raise ValueError("missing low-tier evidence or repeated review")
            elif not all(engine.scan_available(c) for c in a.members):
                raise ValueError("non-fresh first-stage block")
            requests.append(
                Request(
                    a,
                    job.purpose,
                    fresh=tuple(range(len(a.members))) if a.kind != "S0" else (),
                    predicted=self.prices(a, len(job.calls)),
                    reason=self.name,
                )
            )
        return Proposal(
            requests,
            len(requests),
            diag={
                "reserve": job.reserve,
                "completion_hold": job.hold,
                "bands": [x.band.name if x.band else "" for x in job.choices],
            },
        )


def execute(data, public, problem, cat, prices, name, program, seed, forecast):
    if (
        seed not in SEEDS
        or public.bundle.observations
        or public.vault is not None
        or (public.task, public.split) != (data.task, data.split)
    ):
        raise ValueError("need the public view of this query")
    if data.split == "test" and problem.full and (forecast is None or problem.margin(forecast) < 0):
        raise ValueError("missing ex ante quality clearance")
    start = time.monotonic()
    cfg = pilot.config(data.task, data.split, adaptive.POOL[0], seed)
    mech = replace(
        mechanisms_from(cfg["mechanisms"]),
        partition=False,
        schemes=("single",),
        tiers=cat.tiers,
        groups=(("S1", 8), ("S2", 8)) if problem.may_close else (),
        calibration=False,
        exploration=False,
        direction=False,
        upgrades=True,
        probe_alpha=0,
        adaptive_init_tier=False,
        cascade_plans=False,
        mu=False,
        struct_exit=False,
    )
    params = replace(params_from(cfg["params"]), reservation="cover_all", tail_guard=False)
    backend, costs = make_backend(cfg["backend"], data)
    adapter = Adapter(name, problem, prices, program)
    host = Engine(
        problem.query,
        cat,
        public.bundle,
        backend,
        policy=adapter,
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
    if (
        result.stop_reason != "conditional_stages_complete"
        or result.unfulfilled
        or result.unverified
        or result.overruns
    ):
        raise ValueError(f"unfulfilled execution: {result.stop_reason}")
    if data.split == "cal" and problem.full:
        # Measure qualification only. Do not assert an unmeasured quality guarantee.
        direct = {
            c: (d["best"], d["p"]) for c, d in result.decisions.items() if d["status"] == "judged"
        }
        closed = [c for c, d in result.decisions.items() if d["status"] == "closed"]
        if not problem.covered(result.decisions, {c: t for c, (t, _) in direct.items()}, closed):
            raise ValueError("incomplete calibration execution")
        returned = problem.admit(direct)
    else:
        returned = freeze(problem, result.decisions, expected_loss=forecast)
    return result.to_json() | {
        "v3": {
            "name": name,
            "contract": asdict(problem.contract),
            "returned": list(returned),
            "forecast": forecast,
            "diagnostics": adapter.diagnostics,
            "wall": time.monotonic() - start,
        }
    }
