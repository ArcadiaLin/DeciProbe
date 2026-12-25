"""Small constructed cases. No candidate response comes from the real replay backend."""

from dataclasses import replace

from system.v2.contract import Budgets, QueryContract
from system.v2.layer1 import seeded_permutation

from .adapters.synthetic import TIERS, make_domain, response
from .contracts.query import Controls, Job, Requirements
from .optimizer.portfolio import Strategy, World


def synthetic_world(bundle, seed, *, drift=False, reverse=False):
    if dict(bundle.provenance).get("split") != "synthetic":
        raise ValueError("constructed domain required")
    answer = response(seed, drift=drift, reverse=reverse)
    reference = tuple(
        (a.members[0], int(answer(a)))
        for a in bundle.actions
        if a.kind == "S0" and a.tier == TIERS[-1]
    )
    model = f"synthetic-v1/seed={seed}/drift={drift}/reverse={reverse}"
    return World(str(seed), reference, tuple((a.key, answer(a)) for a in bundle.actions), model)


def switch_case():
    b, cat, c = make_domain(2, groups=False)
    cfg = Controls(widths=(1,), groups=(), probe=1, probe_tier=TIERS[0], upgrades=False)
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=6.1))), cfg)
    i0, i1 = seeded_permutation([x.candidate_id for x in b.candidates], cfg.seed)

    def world(y):
        def ans(a):
            if a.members[0] == i0:
                return y
            if a.tier == TIERS[-1]:
                return 1
            return int(a.tier == TIERS[1 + y])

        return World(
            str(y), ((i0, y), (i1, 1)), tuple((a.key, ans(a)) for a in b.actions), "two laws"
        )

    plans = tuple(
        Strategy(f"p{n}t{i}", replace(cfg, probe=n, route_tiers=(TIERS[i],)))
        for n in (1, 0)
        for i in (1, 2)
    )
    return j, b, cat, c, plans, (world(0), world(1))


def costly_case():
    b, cat, costs = make_domain(16, groups=False)
    cfg = Controls(widths=(1,), tiers=(TIERS[-1],), groups=(), prior_weight=1.0)

    def world(j):
        y = {x.candidate_id: int(dict(x.features)["bm25"] % 2 == j) for x in b.candidates}
        return World(
            str(j),
            tuple(y.items()),
            tuple((a.key, y[a.members[0]]) for a in b.actions),
            "two constructed partitions",
        )

    plans = tuple(
        Strategy(f"{n}{s}", replace(cfg, probe=n, access=s))
        for n, s in ((0, "single"), (0, "bm25"), (4, "auto"), (4, "bm25"))
    )
    q = QueryContract(budgets=Budgets(exec=64))
    return Job(Requirements(q), cfg), b, cat, costs, plans, (world(0), world(1))


def presets():
    """Small, frozen CPU examples. Large profiles are opt-in."""
    return {
        "route": {
            "source": {"kind": "synthetic", "n": 16, "seed": 3},
            "query": {"limit": 3, "budgets": {"exec": 10}},
        },
        "coverage": {
            "source": {"kind": "synthetic", "n": 4},
            "query": {"budgets": {"exec": 12}},
            "contract": {"coverage": "logical", "goal": "cost"},
            "controls": {"tiers": TIERS[:1], "groups": ["S2"]},
            "guarantees": {"success": TIERS[:1]},
        },
        "mixed": {
            "source": {"kind": "synthetic", "n": 4},
            "query": {"budgets": {"exec": 15.6}, "epsilon_ref": 4},
            "contract": {"coverage": "direct", "goal": "cost"},
            "controls": {"completion_only": True},
            "guarantees": {"success": [TIERS[0], TIERS[-1]]},
        },
        "expectation": {
            "source": {"kind": "synthetic", "n": 1, "seed": 3, "groups": False},
            "query": {"budgets": {"exec": 8}, "utility_floor": 0.5},
            "contract": {"goal": "cost"},
            "risk": {
                "mode": "expected",
                "quality_scope": "model",
                "plans": ["only_tdec_9b"],
                "include_frozen": False,
                "scenarios": [{"seed": 1}, {"seed": 10}],
                "probabilities": ["1/2", "1/2"],
            },
        },
        "anchors": {
            "source": {"kind": "synthetic", "n": 16, "drift": True, "reverse": True, "seed": 3},
            "controls": {
                "probe": 4,
                "probe_tier": TIERS[0],
                "access": "auto",
                "anchors": 4,
                "local_map": True,
            },
            "query": {"budgets": {"exec": 25, "tune": 25, "audit": 40}, "limit": 4},
            "contract": {"audit_n": 4, "audit_delta": 0.05, "audit_seed": 113},
        },
        "paid": {
            "source": {"kind": "synthetic", "n": 16, "view_cost": 2, "seed": 7},
            "query": {"budgets": {"exec": 22, "part": 2}},
            "controls": {"access": "paid", "probe": 4, "prior_weight": 1},
        },
        "issuance": {
            "source": {"kind": "synthetic", "n": 12, "seed": 3},
            "query": {
                "budgets": {
                    "exec": 30,
                    "audit": 16,
                    "pools": [{"name": "shared", "accounts": ["exec", "audit"], "cap": 23}],
                }
            },
            "contract": {"require_audit": True, "audit_n": 2, "audit_delta": 0.05, "audit_seed": 8},
            "controls": {"widths": [1], "groups": []},
            "guarantees": {"success": TIERS[-1:]},
        },
        "common": {
            "source": {"kind": "synthetic", "n": 4, "seed": 2},
            "strategy": "certified",
            "query": {"limit": 1, "budgets": {"exec": 32}},
            "controls": {"widths": [1]},
            "guarantees": {"success": TIERS[-1:]},
        },
        "unknown": {
            "source": {"kind": "synthetic", "n": 4, "seed": 2},
            "strategy": "certified",
            "unrestricted": True,
            "query": {"limit": 1, "budgets": {"exec": 16}},
            "controls": {"widths": [1]},
            "guarantees": {"success": TIERS[-1:]},
        },
        "protect": {
            "source": {"kind": "synthetic", "n": 16, "seed": 7},
            "query": {"budgets": {"exec": 30}},
            "risk": {
                "mode": "protect",
                "baseline": "adaptive_fixed_2b",
                "scenarios": [{"seed": j} for j in (2, 8, 13)],
            },
        },
        "scale": {
            "source": {"kind": "synthetic", "n": 10000, "drift": True, "reverse": True, "seed": 3},
            "query": {"limit": 100, "budgets": {"exec": 3000}},
            "controls": {"probe": 32, "access": "auto", "cpu_ms": 4000, "max_quotes": 50000},
        },
        "scale_groups": {
            "source": {"kind": "synthetic", "n": 10000, "drift": True, "reverse": True, "seed": 3},
            "query": {"budgets": {"exec": 15000}},
            "controls": {"cpu_ms": 4000, "max_quotes": 50000},
        },
    }
