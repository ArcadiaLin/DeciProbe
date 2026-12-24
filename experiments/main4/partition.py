"""Predeclared finite search for U_P. Each candidate runs as one query.

The 45 original plans are retained unchanged. For each usable free partition
we additionally assign fixed member policies to ordered buckets and multiplex
their requests by card-second share. Only the offline comparison sees utility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import SimpleNamespace

from system.layer2.acquisition.common import digest
from system.v2.api import contract_from, git_state, make_backend, make_policy
from system.v2.config import mechanisms_from, params_from
from system.v2.controller import Engine, Proposal
from system.v2.data import load_bucket_specs, load_features
from system.v2.layer1 import schemes_from_specs

from .grid import ARMS, MAIN, SPECS, TASKS, WA, config

DIAG = ARMS["hindsight_diagnostics"]
STATIC = tuple(DIAG["U_S"]["pool"])
SCHEMES = tuple(s for s in DIAG["U_P"]["schemes"] if s != "single")
WIDTH = 32


def profiles():
    # Slots go from lowest to highest proxy. Every static arm is represented
    # in at least one profile. The two mixing rules also combine direct,
    # cascade and reduction plans within a query.
    tiers = ("0p8b", "2b", "4b", "9b")
    band = "band_cascade_0p8b_9b_t95"
    inter = "interleaved_0p8b_9b_t95"
    ib = "interleaved_0p8b_9b_lex_t95"
    plans = {
        "fixed": tuple(f"fixed_{t}" for t in tiers),
        "lex": tuple(f"lexical_{t}" for t in reversed(tiers)),
        "band": ("fixed_0p8b", band, inter, "fixed_9b"),
        "band_lex": (
            "lexical_0p8b",
            ib,
            "band_cascade_0p8b_9b_lex_t95",
            "band_cascade_2b_9b_lex_t95",
        ),
        "mixed": ("sred_S1_k8_rand_0p8b", "sred_S2_k4_lex_2b", ib, "fixed_9b"),
        "mixed_reverse": ("lexical_4b", band, "sred_S1_k4_lex_2b", "sred_S2_k8_rand_0p8b"),
    }
    reductions = [
        f"{kind}_k{k}_{order}" for order in ("rand", "lex") for k in (4, 8) for kind in ("S1", "S2")
    ]
    for i in range(len(reductions)):
        plans[f"group_{i}"] = tuple(
            f"sred_{reductions[(i + j) % len(reductions)]}_{t}" for j, t in enumerate(tiers)
        )
    if {a for arms in plans.values() for a in arms} != set(STATIC):
        raise ValueError("unrecognized static plan pool")
    return plans


@dataclass(frozen=True)
class Plan:
    scheme: str
    arms: tuple[str, ...]
    share: tuple[int, ...]


PLANS = {
    f"up_{scheme.split('__')[0]}_{label}_{mode}": Plan(scheme, arms, weights)
    for scheme in SCHEMES
    for label, arms in profiles().items()
    for mode, weights in (("uniform", (1, 1, 1, 1)), ("tilted", (1, 2, 3, 4)))
}


def eligible_plans(task):
    specs = load_bucket_specs(task, WA["features_dir"])
    schemes = schemes_from_specs(specs, SCHEMES)
    feats, _ = load_features(task, "test", WA["features_dir"])
    eligible = set()
    for s in schemes:
        if s.paid or s.feature not in ("bm25", "keyword_overlap"):
            continue
        ids = s.assign(feats, {c: f.get(s.feature) for c, f in feats.items()})
        if len(ids) > 1:
            eligible.add(s.name)
    return tuple(key for key, p in PLANS.items() if p.scheme in eligible)


def inventory():
    return {
        "schema": "main4-partition-search-v1",
        "inherited": list(STATIC),
        "plans": {name: asdict(plan) for name, plan in PLANS.items()},
        "eligible": {task: eligible_plans(task) for task in TASKS},
    }


def plan_config(cell, arm, seed):
    plan = PLANS[arm]
    cfg = config(cell, "test", MAIN, seed)
    cfg["strategy"] = {"name": "partition_static", "args": {"plan": arm, **asdict(plan)}}
    cfg["mechanisms"].update(
        schemes=["single", plan.scheme],
        adaptive_init_tier=False,
        exploration=False,
        direction=False,
        mu=False,
        rewave=False,
        calibration=False,
        probe_alpha=0.0,
        reuse_exec_pairs=False,
        struct_exit=False,
    )
    cfg["params"].update(batch={"adaptive": False, "fixed": WIDTH}, tail_guard=False)
    return cfg


class BucketView:
    """Restrict proposal generation to one bucket. Keep global locks and admission."""

    def __init__(self, engine, bucket, strategy):
        self.engine = engine
        self.cands = engine.buckets[bucket].members
        self.perm = sorted(self.cands, key=engine.perm_pos.__getitem__)
        self.store = SimpleNamespace(
            items={c: engine.store.items[c] for c in self.cands}, returned=engine.store.returned
        )
        self.group_index = {}
        if strategy["name"] == "static_reduction":
            args = strategy["args"]
            key = (args["kind"], args["tier"], args["k"])
            groups = engine.group_index.get((bucket, *key), ())
            pos = engine.perm_pos
            if args["order"] == "lexical":
                x = engine.proxy_values(args["feature"])
                order = sorted(self.perm, key=lambda c: -x.get(c, 0.0))
                pos = {c: i for i, c in enumerate(order)}
            self.group_index[("all", *key)] = sorted(
                groups, key=lambda g: (min(pos[c] for c in g.members), g.key)
            )

    def __getattr__(self, name):
        return getattr(self.engine, name)


class PartitionPolicy:
    name = "partition_static"

    def __init__(self, plan):
        self.plan = plan
        self.members = {}
        self.spent = {}
        self.weights = {}
        self.assignment = {}

    def _start(self, engine):
        schemes = schemes_from_specs(engine.bucket_specs, [self.plan.scheme])
        scheme = next(s for s in schemes if s.name == self.plan.scheme)
        if scheme.paid or scheme.feature not in ("bm25", "keyword_overlap"):
            raise ValueError("only frozen free partitions are allowed")
        assignment = scheme.assign(engine.cands, engine.proxy_values(scheme.feature))
        if len(assignment) < 2:
            raise ValueError("not a heterogeneous partition")
        engine.set_partition(scheme, assignment)
        engine.refresh_bucket_stats()

        def rank(bucket):
            return (
                {"missing": -2, "zero": -1}[bucket]
                if bucket in ("zero", "missing")
                else int(bucket[1:])
            )

        buckets = sorted(assignment, key=rank)
        for i, b in enumerate(buckets):
            slot = round(i * 3 / (len(buckets) - 1))
            name = self.plan.arms[slot]
            strat = SPECS[name]["strategy"]
            policy, _, _ = make_policy(
                strat["name"], strat["args"], engine.catalog, engine.contract, engine.m, engine.P
            )
            self.members[b] = (policy, BucketView(engine, b, strat))
            self.spent[b] = 0.0
            self.weights[b] = len(assignment[b]) * self.plan.share[slot]
            self.assignment[b] = name

    def propose(self, engine, rec):
        rec["phase"] = self.name
        if not self.members:
            self._start(engine)
        if engine.waves:
            last = engine.waves[-1]
            for result in last.get("results", ()):
                a = engine.actions[result["key"]]
                self.spent[engine.store.items[a.members[0]].bucket] += result["charge"]
        proposals = {b: child.propose(view, {}) for b, (child, view) in self.members.items()}
        queues = {b: list(reversed(p.requests)) for b, p in proposals.items() if p.requests}
        projected = dict(self.spent)
        reqs = []
        # Weighted fair scheduling. The ledger alone enforces the query cap.
        # Include prior verification costs, and let other buckets use slack.
        while queues and len(reqs) < WIDTH:
            b = min(
                queues,
                key=lambda x: ((projected[x] + queues[x][-1].predicted) / self.weights[x], x),
            )
            r = queues[b].pop()
            if any(engine.store.items[c].bucket != b for c in r.action.members):
                raise ValueError("cross-bucket request")
            projected[b] += r.predicted
            reqs.append(r)
            if not queues[b]:
                del queues[b]
        stop = None
        if not reqs and not engine.obligations:
            stop = (
                "quota_filled"
                if any(p.stop == "quota_filled" for p in proposals.values())
                else "domain_exhausted"
            )
        return Proposal(
            reqs,
            WIDTH,
            stop,
            {
                "policy": self.name,
                "assignment": self.assignment,
                "weights": self.weights,
                "settled_before": dict(self.spent),
            },
        )


def run_plan(cfg, data, catalog):
    name = cfg["strategy"]["args"]["plan"]
    plan = PLANS[name]
    if cfg["split"] != "test" or data.split != "test" or data.task != cfg["task"]:
        raise ValueError("invalid diagnostic data binding")
    if cfg["strategy"]["args"] != {"plan": name, **asdict(plan)}:
        raise ValueError("modified partition plan")
    backend, costs = make_backend(cfg["backend"], data)
    contract = contract_from(cfg["query"], data, costs)
    mech, params = mechanisms_from(cfg["mechanisms"]), params_from(cfg["params"])
    provenance = (
        git_state()
        | dict(data.provenance)
        | {
            "backend": cfg["backend"]["kind"],
            "strategy": "partition_static",
            "config_sha256": digest(cfg),
        }
    )
    engine = Engine(
        contract,
        catalog,
        data.bundle,
        backend,
        policy=PartitionPolicy(plan),
        mechanisms=mech,
        params=params,
        cost_model=costs,
        vault=data.vault,
        bucket_specs=data.bucket_specs,
        provenance=provenance,
    )
    result = engine.run()
    result.config["strategy_args"] = cfg["strategy"]["args"]
    result.config["source_config"] = cfg
    result.provenance["backend_provenance"] = dict(backend.provenance())
    return result
